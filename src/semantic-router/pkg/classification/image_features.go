package classification

import (
	"bytes"
	"context"
	"encoding/base64"
	"image"
	_ "image/jpeg"
	_ "image/png"
	"math"
	"strings"
)

const (
	// MaxImageFeatureCandidates caps total decoding work per request.
	MaxImageFeatureCandidates = 4

	maxFeatureImageBytes  = 2 << 20
	maxFeatureImagePixels = 4 << 20
	featureImageSide      = 384
)

// Indexes of imageFeatures, in config.ImageFeatureNames order.
const (
	featureBlur = iota
	featureEdgeDensity
	featureSkew
	featureBlankness
	featureSmallDimensions
	featureLowContrast
	featureSparsity
	featureNoise
	featureBlockArtifacts
	featureGlare
	featureUnevenLighting
	featureMixedSharpness
	featureGrayscaleEntropy
	imageFeatureCount
)

// imageFeatures holds scores in [0, 1]. A score without evidence stays unknown
// and never reads as zero.
type imageFeatures struct {
	value [imageFeatureCount]float64
	known [imageFeatureCount]bool
}

func (f *imageFeatures) set(feature int, score float64) {
	f.value[feature], f.known[feature] = min(1, max(0, score)), true
}

// aggregateImageFeatures takes each score's maximum over the images that have
// it, so one unknown score does not hide the others.
func aggregateImageFeatures(ctx context.Context, images []string) imageFeatures {
	var maxima imageFeatures
	for _, url := range images[:min(len(images), MaxImageFeatureCandidates)] {
		if ctx.Err() != nil {
			break
		}
		features, _ := extractInlineImageFeatures(ctx, url)
		for feature, known := range features.known {
			if known {
				maxima.set(feature, max(maxima.value[feature], features.value[feature]))
			}
		}
	}
	if ctx.Err() != nil {
		return imageFeatures{}
	}
	return maxima
}

// extractInlineImageFeatures intentionally accepts only bounded PNG and JPEG
// data URLs. Failure is distinct from a valid image scoring zero.
func extractInlineImageFeatures(ctx context.Context, url string) (imageFeatures, bool) {
	header, payload, ok := strings.Cut(url, ",")
	if !ok || (header != "data:image/png;base64" && header != "data:image/jpeg;base64") || len(payload) > base64.StdEncoding.EncodedLen(maxFeatureImageBytes) {
		return imageFeatures{}, false
	}
	if ctx.Err() != nil {
		return imageFeatures{}, false
	}
	data, err := base64.StdEncoding.DecodeString(payload)
	if err != nil || len(data) > maxFeatureImageBytes {
		return imageFeatures{}, false
	}
	reader := featureImageReader{ctx: ctx, data: *bytes.NewReader(data)}
	cfg, format, err := image.DecodeConfig(&reader)
	if err != nil || header != "data:image/"+format+";base64" || cfg.Width < 3 || cfg.Height < 3 || cfg.Width > maxFeatureImagePixels/cfg.Height {
		return imageFeatures{}, false
	}
	reader.data.Reset(data)
	im, _, err := image.Decode(&reader)
	if err != nil || im.Bounds().Size() != image.Pt(cfg.Width, cfg.Height) {
		return imageFeatures{}, false
	}
	return measureImageFeatures(ctx, im)
}

// The standard decoders do not take a context. Check it as they consume the
// compressed bytes, as well as while reducing the decoded pixels.
type featureImageReader struct {
	ctx  context.Context
	data bytes.Reader
}

func (r *featureImageReader) Read(p []byte) (int, error) {
	if err := r.ctx.Err(); err != nil {
		return 0, err
	}
	return r.data.Read(p)
}

func measureImageFeatures(ctx context.Context, im image.Image) (imageFeatures, bool) {
	b := im.Bounds()
	w, h := b.Dx(), b.Dy()
	if side := max(w, h); side > featureImageSide {
		w, h = max(3, w*featureImageSide/side), max(3, h*featureImageSide/side)
	}
	grid := newFeatureGrid(w, h, b.Dx(), b.Dy())
	gray, ok := averageFeaturePixels(ctx, im, b, w, h, grid)
	if !ok {
		return imageFeatures{}, false
	}
	var features imageFeatures
	measureGrayFeatures(&features, gray, w, h)
	features.set(featureSmallDimensions, 1-float64(min(b.Dx(), b.Dy()))/featureImageSide)
	if len(gray) >= featureMinSamples {
		measureGrayQuality(&features, gray, w, h, grid)
		tiles, ok := readFeatureTiles(ctx, im, b)
		if !ok {
			return imageFeatures{}, false
		}
		detail, ok := readFeatureDetailTiles(ctx, im, b, gray, w, h)
		if !ok {
			return imageFeatures{}, false
		}
		measureTileQuality(&features, tiles, detail)
	}
	if ctx.Err() != nil {
		return imageFeatures{}, false
	}
	return features, true
}

// Box-average grayscale when reducing dimensions to avoid aliasing dense
// patterns into spurious edges. Accumulate a row at a time for cancellation.
// A non-nil grid counts every pixel in its cells.
func averageFeaturePixels(ctx context.Context, im image.Image, b image.Rectangle, w, h int, grid *featureGrid) ([]float64, bool) {
	gray := make([]float64, w*h)
	grayAt := featureGraySampler(im)
	xBounds := make([]int, w+1)
	for x := range xBounds {
		xBounds[x] = b.Min.X + x*b.Dx()/w
	}
	for y := range h {
		row := gray[y*w : (y+1)*w]
		y0, y1 := b.Min.Y+y*b.Dy()/h, b.Min.Y+(y+1)*b.Dy()/h
		for sy := y0; sy < y1; sy++ {
			if ctx.Err() != nil {
				return nil, false
			}
			if grid != nil {
				cells := grid.hists[y*grid.gy/h*grid.gx:]
				for x, sum := range row {
					hist := &cells[x*grid.gx/w]
					for sx := xBounds[x]; sx < xBounds[x+1]; sx++ {
						v := grayAt(sx, sy)
						sum += v
						hist[featureGrayBin(v)]++
					}
					row[x] = sum
				}
				continue
			}
			for x, sum := range row {
				for sx := xBounds[x]; sx < xBounds[x+1]; sx++ {
					sum += grayAt(sx, sy)
				}
				row[x] = sum
			}
		}
		for x := range row {
			row[x] /= float64((xBounds[x+1] - xBounds[x]) * (y1 - y0))
		}
	}
	return gray, true
}

// Use concrete pixels from the PNG/JPEG decoders without allocating a
// color.Color per pixel. Keep the GrayModel conversion and white background.
func featureGraySampler(im image.Image) func(int, int) float64 {
	switch img := im.(type) {
	case *image.Gray:
		return func(x, y int) float64 { return float64(img.GrayAt(x, y).Y) }
	case *image.RGBA:
		return func(x, y int) float64 { return featureGrayOnWhite(img.RGBAAt(x, y).RGBA()) }
	case *image.YCbCr:
		return func(x, y int) float64 { return featureGrayOnWhite(img.YCbCrAt(x, y).RGBA()) }
	case image.RGBA64Image:
		return func(x, y int) float64 { return featureGrayOnWhite(img.RGBA64At(x, y).RGBA()) }
	default:
		return func(x, y int) float64 { return featureGrayOnWhite(im.At(x, y).RGBA()) }
	}
}

func featureGrayOnWhite(r, g, b, a uint32) float64 {
	// image/color.GrayModel uses the JFIF coefficients on premultiplied RGB.
	gray := (19595*r + 38470*g + 7471*b + 1<<15) >> 24
	return float64(gray + ((0xffff - a) >> 8))
}

func measureGrayFeatures(features *imageFeatures, gray []float64, w, h int) {
	var lapSum, lapSquares, dx, dy float64
	for y := range h {
		for x := range w {
			i := y*w + x
			if x > 0 {
				dx += math.Abs(gray[i] - gray[i-1])
			}
			if y > 0 {
				dy += math.Abs(gray[i] - gray[i-w])
			}
			if x > 0 && x < w-1 && y > 0 && y < h-1 {
				lap := gray[i-1] + gray[i+1] + gray[i-w] + gray[i+w] - 4*gray[i]
				lapSum += lap
				lapSquares += lap * lap
			}
		}
	}
	n := float64((w - 2) * (h - 2))
	mean := lapSum / n
	variance := lapSquares/n - mean*mean
	edge := (dx/float64(h*(w-1)) + dy/float64(w*(h-1))) / (2 * 255)
	features.set(featureBlur, 1-variance/180)
	features.set(featureEdgeDensity, edge/0.025)
}
