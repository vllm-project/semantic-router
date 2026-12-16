package classification

import (
	"bytes"
	"context"
	"encoding/base64"
	"image"
	"image/color"
	"image/jpeg"
	"image/png"
	"math"
	"math/rand/v2"
	"slices"
	"testing"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
)

func fixtureURL(t *testing.T, w, h, jpegQuality int, pixel func(x, y int) float64) string {
	t.Helper()
	im := fixtureGray(w, h, pixel)
	if jpegQuality == 0 {
		return fixturePNG(t, im)
	}
	var buf bytes.Buffer
	if err := jpeg.Encode(&buf, im, &jpeg.Options{Quality: jpegQuality}); err != nil {
		t.Fatal(err)
	}
	return "data:image/jpeg;base64," + base64.StdEncoding.EncodeToString(buf.Bytes())
}

func fixtureGray(w, h int, pixel func(x, y int) float64) *image.Gray {
	im := image.NewGray(image.Rect(0, 0, w, h))
	for y := range h {
		for x := range w {
			im.SetGray(x, y, color.Gray{Y: uint8(min(255, max(0, math.Round(pixel(x, y)))))})
		}
	}
	return im
}

func fixturePNG(t *testing.T, im image.Image) string {
	t.Helper()
	var buf bytes.Buffer
	if err := png.Encode(&buf, im); err != nil {
		t.Fatal(err)
	}
	return "data:image/png;base64," + base64.StdEncoding.EncodeToString(buf.Bytes())
}

// fixtureCroppedJPEG compresses a smooth image as a quality 10 JPEG and
// returns it whole and with its first row and column cut off, both saved
// without further loss.
func fixtureCroppedJPEG(t *testing.T) (whole, cropped string) {
	t.Helper()
	var buf bytes.Buffer
	if err := jpeg.Encode(&buf, fixtureGray(257, 257, fixtureSmooth), &jpeg.Options{Quality: 10}); err != nil {
		t.Fatal(err)
	}
	im, err := jpeg.Decode(&buf)
	if err != nil {
		t.Fatal(err)
	}
	sub := im.(interface {
		SubImage(image.Rectangle) image.Image
	})
	return fixturePNG(t, sub.SubImage(image.Rect(0, 0, 256, 256))), fixturePNG(t, sub.SubImage(image.Rect(1, 1, 257, 257)))
}

// fixtureDecodedJPEG compresses a w×h image as a JPEG of the given quality and
// decodes it, ready to be cropped.
func fixtureDecodedJPEG(t *testing.T, w, h, quality int, pixel func(int, int) float64) interface {
	SubImage(image.Rectangle) image.Image
} {
	t.Helper()
	var buf bytes.Buffer
	if err := jpeg.Encode(&buf, fixtureGray(w, h, pixel), &jpeg.Options{Quality: quality}); err != nil {
		t.Fatal(err)
	}
	im, err := jpeg.Decode(&buf)
	if err != nil {
		t.Fatal(err)
	}
	return im.(interface {
		SubImage(image.Rectangle) image.Image
	})
}

func fixtureScores(t *testing.T, url string) imageFeatures {
	t.Helper()
	features, ok := extractInlineImageFeatures(t.Context(), url)
	if !ok || !features.known[featureBlur] {
		t.Fatalf("fixture was not usable")
	}
	return features
}

// fixtureFloorFree marks the scores an image under featureMinSamples pixels
// still has.
var fixtureFloorFree = [imageFeatureCount]bool{featureBlur: true, featureEdgeDensity: true, featureSmallDimensions: true}

func fixtureFlat(v float64) func(int, int) float64 { return func(int, int) float64 { return v } }

func fixtureStripes(x, _ int) float64 { return float64(x % 4 / 2 * 255) }

func fixtureRamp(degrees float64) func(int, int) float64 {
	cos, sin := math.Cos(degrees*math.Pi/180), math.Sin(degrees*math.Pi/180)
	return func(x, y int) float64 { return 20 + .5*(float64(x)*cos+float64(y)*sin) }
}

func fixtureNoise(sigma float64) func(int, int) float64 {
	r := rand.New(rand.NewPCG(8132, uint64(sigma)))
	return func(int, int) float64 { return 128 + sigma*r.NormFloat64() }
}

func fixtureSpot(background float64) func(int, int) float64 {
	return fixtureSpotAt(128, 128, 24, background)
}

// fixtureSpotAt is a clipped highlight of radius r centred on cx, cy.
func fixtureSpotAt(cx, cy, r int, background float64) func(int, int) float64 {
	return func(x, y int) float64 {
		if (x-cx)*(x-cx)+(y-cy)*(y-cy) < r*r {
			return 255
		}
		return background
	}
}

// fixtureShift moves a pattern dx right and dy down.
func fixtureShift(pixel func(int, int) float64, dx, dy int) func(int, int) float64 {
	return func(x, y int) float64 { return pixel(x-dx, y-dy) }
}

// fixtureRuled draws a dark rule on every pitch-th row, starting at row.
func fixtureRuled(pitch, row int) func(int, int) float64 {
	return func(_, y int) float64 {
		if y%pitch == row {
			return 40
		}
		return 230
	}
}

// fixtureTransposed swaps a pattern's rows and columns.
func fixtureTransposed(pixel func(int, int) float64) func(int, int) float64 {
	return func(x, y int) float64 { return pixel(y, x) }
}

// fixtureTones draws ink where at holds and paper elsewhere. Neither tone is
// pure black or white, so no block is skipped as clipped.
func fixtureTones(at func(x, y int) bool) func(int, int) float64 {
	return func(x, y int) float64 {
		if at(x, y) {
			return 40
		}
		return 200
	}
}

// fixtureDisc is a disc of radius r centred on cx, cy.
func fixtureDisc(cx, cy, r int, inside, outside float64) func(int, int) float64 {
	return func(x, y int) float64 {
		if (x-cx)*(x-cx)+(y-cy)*(y-cy) < r*r {
			return inside
		}
		return outside
	}
}

// fixtureBanner is a white band from row top to a third of a 256-pixel image,
// on dark gray.
func fixtureBanner(top int) func(int, int) float64 {
	return func(x, y int) float64 {
		if y >= top && y < 85 && x > 64 && x < 192 {
			return 255
		}
		return 90
	}
}

// fixtureDetail sums waves of every period from 4 to 64 pixels, the longer
// ones stronger, like the detail of a photo.
func fixtureDetail() func(int, int) float64 {
	r := rand.New(rand.NewPCG(8132, 2))
	type wave struct{ kx, ky, phase, amplitude float64 }
	waves := make([]wave, 48)
	for i := range waves {
		period, angle := 4*math.Pow(16, float64(i)/47), r.Float64()*math.Pi
		waves[i] = wave{2 * math.Pi * math.Cos(angle) / period, 2 * math.Pi * math.Sin(angle) / period, 2 * math.Pi * r.Float64(), 3 * period / 4}
	}
	return func(x, y int) float64 {
		v := 128.
		for _, w := range waves {
			v += w.amplitude * math.Sin(w.kx*float64(x)+w.ky*float64(y)+w.phase)
		}
		return v
	}
}

// fixtureColumnText is lines of 2-pixel strokes on a 7-pixel pitch, in
// columns 240 pixels wide.
func fixtureColumnText(x, y int) float64 {
	if y%24 >= 2 && y%24 < 12 && x%7 < 2 && x/60%5 != 4 {
		return 40
	}
	return 230
}

// fixtureParagraph sets lines of text in the box from x0, y0 to x1, y1 of a
// white page.
func fixtureParagraph(x0, y0, x1, y1 int) func(int, int) float64 {
	return func(x, y int) float64 {
		if x >= x0 && x < x1 && y >= y0 && y < y1 && y%28 >= 3 && y%28 < 14 && x%9 < 2 {
			return 30
		}
		return 245
	}
}

// fixtureWords puts one short word, 20 × 10 pixels of ink in a 40 × 10 box,
// in each 256-pixel square of a page.
func fixtureWords(x, y int) float64 {
	if x%256 >= 108 && x%256 < 148 && y%256 >= 123 && y%256 < 133 && x%4 < 2 {
		return 40
	}
	return 230
}

// fixtureFaintRules draws a light gray rule on every 16th row of white paper.
func fixtureFaintRules(_, y int) float64 {
	if y%16 == 0 {
		return 200
	}
	return 255
}

func fixtureChecker(side int) func(int, int) float64 {
	return func(x, y int) float64 { return float64((x/side + y/side) % 2 * 255) }
}

// fixtureHatching is diagonal bands 4 pixels wide without clipping or
// noise: every 8×8 block has edges and none is smooth.
func fixtureHatching(x, y int) float64 { return float64(60 + 140*((x+y)%8/4)) }

// fixtureColumns has an 8-pixel grid of columns but no compression.
func fixtureColumns(x, _ int) float64 { return float64(40 + 160*(x/8%2)) }

// fixtureRect centres a square of the given side on a 256×256 page.
func fixtureRect(side int, ink, paper float64) func(int, int) float64 {
	return func(x, y int) float64 {
		if 2*x >= 256-side && 2*x < 256+side && 2*y >= 256-side && 2*y < 256+side {
			return ink
		}
		return paper
	}
}

// fixtureMargin leaves three quarters of the image plain.
func fixtureMargin(x, y int) float64 {
	if x < 192 {
		return 128
	}
	return fixtureSmooth(x, y)
}

// fixtureHalf puts left on the left half and right on the rest.
func fixtureHalf(left, right func(int, int) float64) func(int, int) float64 {
	return func(x, y int) float64 {
		if x < 128 {
			return left(x, y)
		}
		return right(x, y)
	}
}

func fixtureGradient(left, right float64) func(int, int) float64 {
	return func(x, _ int) float64 { return left + (right-left)*float64(x)/255 }
}

func fixtureMosaic(x, y int) float64 { return float64((x/8*37+y/8*91)%200 + 20) }

func fixtureSmooth(x, y int) float64 {
	return 128 + 100*math.Sin(float64(x)/9+float64(y)/14)
}

// fixtureSoftFrom is sharp left of x0 and soft from there on.
func fixtureSoftFrom(x0 int) func(int, int) float64 {
	return func(x, y int) float64 {
		if x < x0 {
			return fixtureStripes(x, y)
		}
		return 128 + 100*math.Sin(float64(x)*math.Pi/16)
	}
}

// fixturePatch shows a pattern in one 16-pixel square of a white image.
func fixturePatch(pixel func(int, int) float64) func(int, int) float64 {
	return func(x, y int) float64 {
		if x/16 == 2 && y/16 == 2 {
			return pixel(x, y)
		}
		return 255
	}
}

// fixtureGrainyText is short dark strokes on light paper with grain, as in a
// photographed page. The grain's own directions hide the lines' direction
// until the strokes are blurred together.
func fixtureGrainyText() func(int, int) float64 {
	grain := fixtureNoise(10)
	return func(x, y int) float64 {
		paper := 220.
		if y%8 < 2 && x%6 < 3 {
			paper = 40
		}
		return paper + grain(x, y) - 128
	}
}

// fixtureBright moves a pattern centred on 128 up to paper at 230.
func fixtureBright(pixel func(int, int) float64) func(int, int) float64 {
	return func(x, y int) float64 { return pixel(x, y) + 102 }
}

// fixtureStrokes draws one-pixel strokes, like small text.
func fixtureStrokes(ink, paper float64) func(int, int) float64 {
	return func(x, y int) float64 {
		if y%10 < 6 && x%5 == 0 {
			return ink
		}
		return paper
	}
}

// fixtureWave is a pattern of parallel lines tilted by degrees.
func fixtureWave(degrees float64) func(int, int) float64 {
	cos, sin := math.Cos(degrees*math.Pi/180), math.Sin(degrees*math.Pi/180)
	return func(x, y int) float64 { return 128 + 100*math.Sin((float64(x)*cos+float64(y)*sin)*math.Pi/20) }
}

func fixtureSquare(side int) func(int, int) float64 {
	return func(x, y int) float64 {
		if x < side && y < side {
			return 0
		}
		return 255
	}
}

func TestImageQualityFeatureScoresRiseWithTheirProperty(t *testing.T) {
	for _, tc := range []struct {
		name        string
		feature     int
		lower, more string
	}{
		{"skew", featureSkew, fixtureURL(t, 256, 256, 0, fixtureRamp(10)), fixtureURL(t, 256, 256, 0, fixtureRamp(30))},
		{"blankness", featureBlankness, fixtureURL(t, 256, 256, 0, fixtureStripes), fixtureURL(t, 256, 256, 0, func(x, y int) float64 {
			if x < 128 {
				return 200
			}
			return fixtureStripes(x, y)
		})},
		{"small dimensions", featureSmallDimensions, fixtureURL(t, 300, 200, 0, fixtureStripes), fixtureURL(t, 300, 60, 0, fixtureStripes)},
		{
			"low contrast", featureLowContrast, fixtureURL(t, 256, 256, 0, func(x, y int) float64 { return 30 + fixtureStripes(x, y)*205/255 }),
			fixtureURL(t, 256, 256, 0, func(x, y int) float64 { return 150 + fixtureStripes(x, y)*40/255 }),
		},
		{"sparsity", featureSparsity, fixtureURL(t, 256, 256, 0, fixtureSquare(128)), fixtureURL(t, 256, 256, 0, fixtureSquare(32))},
		// The white border is the background, so the larger dark square is more
		// foreground even though it is the larger class.
		{"sparsity of a growing mark", featureSparsity, fixtureURL(t, 256, 256, 0, fixtureRect(224, 0, 255)), fixtureURL(t, 256, 256, 0, fixtureRect(170, 0, 255))},
		{"noise", featureNoise, fixtureURL(t, 256, 256, 0, fixtureNoise(4)), fixtureURL(t, 256, 256, 0, fixtureNoise(12))},
		// Nine whole 8×8 blocks, every one of them needed.
		{"noise on the smallest image", featureNoise, fixtureURL(t, 24, 24, 0, fixtureNoise(4)), fixtureURL(t, 24, 24, 0, fixtureNoise(12))},
		// Strong grain clips some pixels of every block on bright paper.
		// Only the smooth half shows noise; the hatching beside it has none.
		{"noise beside texture", featureNoise, fixtureURL(t, 256, 256, 0, fixtureHalf(fixtureHatching, fixtureFlat(128))), fixtureURL(t, 256, 256, 0, fixtureHalf(fixtureHatching, fixtureNoise(8)))},
		{"noise on bright paper", featureNoise, fixtureURL(t, 256, 256, 0, fixtureBright(fixtureNoise(4))), fixtureURL(t, 256, 256, 0, fixtureBright(fixtureNoise(20)))},
		{"block artifacts", featureBlockArtifacts, fixtureURL(t, 256, 256, 0, fixtureSmooth), fixtureURL(t, 256, 256, 10, fixtureSmooth)},
		// Blocks already show on smooth shading at quality 50.
		{"block artifacts at quality 50", featureBlockArtifacts, fixtureURL(t, 256, 256, 0, fixtureSmooth), fixtureURL(t, 256, 256, 50, fixtureSmooth)},
		// A plain margin has no steps to compare, so even a wide one does not
		// hide the blocks beside it, as on a page with little text.
		{"block artifacts beside a wide plain margin", featureBlockArtifacts, fixtureURL(t, 256, 256, 0, fixtureMargin), fixtureURL(t, 256, 256, 10, fixtureMargin)},
		{"glare", featureGlare, fixtureURL(t, 256, 256, 0, fixtureSpot(200)), fixtureURL(t, 256, 256, 0, fixtureSpot(60))},
		{"uneven lighting", featureUnevenLighting, fixtureURL(t, 256, 256, 0, fixtureGradient(210, 190)), fixtureURL(t, 256, 256, 0, fixtureGradient(240, 120))},
		{"mixed sharpness", featureMixedSharpness, fixtureURL(t, 256, 256, 0, fixtureStripes), fixtureURL(t, 256, 256, 0, fixtureSoftFrom(128))},
		{"grayscale entropy", featureGrayscaleEntropy, fixtureURL(t, 256, 256, 0, fixtureStripes), fixtureURL(t, 256, 256, 0, fixtureRamp(0))},
	} {
		t.Run(tc.name, func(t *testing.T) {
			lower, more := fixtureScores(t, tc.lower), fixtureScores(t, tc.more)
			if !lower.known[tc.feature] || !more.known[tc.feature] {
				t.Fatalf("unknown score: lower %v, more %v", lower.known[tc.feature], more.known[tc.feature])
			}
			if l, m := lower.value[tc.feature], more.value[tc.feature]; l < 0 || m > 1 || l >= m {
				t.Fatalf("scores %v then %v; want 0 <= lower < more <= 1", l, m)
			}
		})
	}
	// A JPEG grid that no longer starts at the origin still scores.
	if shifted := fixtureScores(t, fixtureURL(t, 256, 256, 0, func(x, y int) float64 { return fixtureMosaic(x+3, y+5) })); shifted.value[featureBlockArtifacts] != 1 {
		t.Fatalf("shifted block grid = %v", shifted.value[featureBlockArtifacts])
	}
}

// From 64 pixels, the tiles along a side hold lines of both halves of the
// 16-pixel period, so blocks show however the image is cropped.
func TestImageQualityBlockArtifactsAtEverySize(t *testing.T) {
	jpeg := fixtureDecodedJPEG(t, 256, 256, 10, fixtureSmooth)
	for size := 64; size <= 130; size++ {
		for _, r := range []image.Rectangle{image.Rect(0, 0, 256, size), image.Rect(0, 0, size, 256)} {
			got := fixtureScores(t, fixturePNG(t, jpeg.SubImage(r)))
			if !got.known[featureBlockArtifacts] || got.value[featureBlockArtifacts] < .8 {
				t.Fatalf("%v: %v (known %v)", r.Size(), got.value[featureBlockArtifacts], got.known[featureBlockArtifacts])
			}
		}
	}
}

// Harder compression never shows fewer blocks: on smooth shading, where they
// show first, and on detail of every size, which hides the faint blocks of a
// good JPEG as it does from the eye.
func TestImageQualityBlockArtifactsGrowWithCompression(t *testing.T) {
	for _, tc := range []struct {
		name  string
		pixel func(int, int) float64
	}{
		{"smooth shading", fixtureSmooth},
		{"detail", fixtureDetail()},
		// Blocks on most of the image score as they do alone.
		{"beside a plain margin", func(x, y int) float64 {
			if x < 96 {
				return 128
			}
			return fixtureSmooth(x, y)
		}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			last := 0.
			for _, quality := range []int{90, 75, 50, 25, 10} {
				got := fixtureScores(t, fixtureURL(t, 256, 256, quality, tc.pixel))
				score := got.value[featureBlockArtifacts]
				if !got.known[featureBlockArtifacts] || score < last-.02 || quality == 90 && score > .1 {
					t.Fatalf("quality %d: %v (known %v) after %v", quality, score, got.known[featureBlockArtifacts], last)
				}
				last = max(last, score)
			}
			if last < .8 {
				t.Fatalf("quality 10: %v", last)
			}
		})
	}
}

func TestImageQualityFeatureScoresOnKnownImages(t *testing.T) {
	for _, tc := range []struct {
		name    string
		url     string
		feature int
		want    float64
	}{
		// A measured zero is a valid score.
		{"level ramp has no skew", fixtureURL(t, 256, 256, 0, fixtureRamp(0)), featureSkew, 0},
		{"grainy level text has no skew", fixtureURL(t, 256, 256, 0, fixtureGrainyText()), featureSkew, 0},
		{"stripes have no blank cells", fixtureURL(t, 256, 256, 0, fixtureStripes), featureBlankness, 0},
		// One rule across each 32-pixel cell is 3% of its pixels.
		{"one faint rule per cell is a mark", fixtureURL(t, 256, 256, 0, func(_, y int) float64 { return float64(255 - 55*(1-min(1, (y+16)%32))) }), featureBlankness, 0},
		// In a 256-pixel cell, one rule or one word is under 1% of the pixels.
		{"a rule across each cell of a large page is a mark", fixtureURL(t, 2048, 2048, 0, fixtureRuled(256, 1)), featureBlankness, 0},
		{"a word in each cell of a large page is a mark", fixtureURL(t, 2048, 2048, 0, fixtureWords), featureBlankness, 0},
		// A full stop is 6 of a 32-pixel cell's 1024 pixels.
		{"a dot in each cell is a mark", fixtureURL(t, 256, 256, 0, func(x, y int) float64 {
			if x%32 >= 15 && x%32 < 18 && y%32 >= 15 && y%32 < 17 {
				return 40
			}
			return 230
		}), featureBlankness, 0},
		{"large image is not small", fixtureURL(t, 384, 400, 0, fixtureStripes), featureSmallDimensions, 0},
		{"black and white is full contrast", fixtureURL(t, 256, 256, 0, fixtureStripes), featureLowContrast, 0},
		{"one dark mark is full contrast", fixtureURL(t, 256, 256, 0, fixtureSquare(16)), featureLowContrast, 0},
		{"mostly covered page has no sparsity", fixtureURL(t, 256, 256, 0, fixtureRect(224, 0, 255)), featureSparsity, 0},
		{"mid gray has no noise", fixtureURL(t, 256, 256, 0, fixtureFlat(128)), featureNoise, 0},
		{"smooth shading has no noise", fixtureURL(t, 256, 256, 0, fixtureSmooth), featureNoise, 0},
		// Nine whole 8×8 blocks.
		{"24 pixel gray square has no noise", fixtureURL(t, 24, 24, 0, fixtureFlat(128)), featureNoise, 0},
		{"unit ramp has no blocks", fixtureURL(t, 256, 256, 0, func(x, _ int) float64 { return float64(x) }), featureBlockArtifacts, 0},
		// Edges on the 8-pixel grid along one direction only, and edges that do
		// not repeat, are content rather than compression.
		{"columns on the 8-pixel grid are not blocks", fixtureURL(t, 256, 64, 0, fixtureColumns), featureBlockArtifacts, 0},
		{"one dark square is not a block grid", fixtureURL(t, 256, 256, 0, fixtureRect(170, 0, 255)), featureBlockArtifacts, 0},
		// Text lines on an 8-pixel pitch, as in a code editor, repeat one way only.
		{"rows every 8 pixels are not blocks", fixtureURL(t, 256, 256, 0, func(x, y int) float64 {
			if y%8 == 0 {
				return 30
			}
			return fixtureSmooth(x, 0)
		}), featureBlockArtifacts, 0},
		{"white page has no glare", fixtureURL(t, 256, 256, 0, func(_, y int) float64 { return float64(255 * min(1, y%16)) }), featureGlare, 0},
		{"white border around a dark square is not glare", fixtureURL(t, 256, 256, 0, fixtureRect(170, 0, 255)), featureGlare, 0},
		{"white page under a dark bar has no glare", fixtureURL(t, 256, 256, 0, func(_, y int) float64 { return float64(40 + 215*min(1, y/32)) }), featureGlare, 0},
		{"even gray has even lighting", fixtureURL(t, 256, 256, 0, fixtureFlat(200)), featureUnevenLighting, 0},
		{"page beside a dark desk is evenly lit", fixtureURL(t, 256, 256, 0, func(x, _ int) float64 { return float64(240 - 200*min(1, x/128)) }), featureUnevenLighting, 0},
		{"same stripes are equally sharp", fixtureURL(t, 256, 256, 0, fixtureStripes), featureMixedSharpness, 0},
		{"stripes at two contrasts are equally sharp", fixtureURL(t, 256, 256, 0, func(x, y int) float64 {
			return fixtureStripes(x, y) * float64(255-205*min(1, x/128)) / 255
		}), featureMixedSharpness, 0},
		{"one gray has no entropy", fixtureURL(t, 256, 256, 0, fixtureFlat(90)), featureGrayscaleEntropy, 0},
		// Exact scores.
		{"sideways ramp has no skew", fixtureURL(t, 256, 256, 0, fixtureRamp(90)), featureSkew, 0},
		{"30 degree ramp", fixtureURL(t, 256, 256, 0, fixtureRamp(30)), featureSkew, 30. / 45},
		{"ramp tilted the other way", fixtureURL(t, 256, 256, 0, fixtureRamp(-30)), featureSkew, 30. / 45},
		{"45 degrees is the most skew", fixtureURL(t, 256, 256, 0, fixtureRamp(45)), featureSkew, 1},
		{"flat image is blank", fixtureURL(t, 256, 256, 0, fixtureFlat(200)), featureBlankness, 1},
		{"light grain leaves a page blank", fixtureURL(t, 256, 256, 0, fixtureNoise(5)), featureBlankness, 1},
		// The grain's cells are marked already; the paper beside them is plain.
		{"paper beside a grainy half stays blank", fixtureURL(t, 256, 256, 0, fixtureHalf(fixtureNoise(30), fixtureFlat(230))), featureBlankness, .5},
		{"faint speckle leaves paper blank", fixtureURL(t, 256, 256, 0, func(x, y int) float64 {
			if (x*7919+y*104729)%10 == 0 {
				return 222
			}
			return 230
		}), featureBlankness, 1},
		// Grain of 5.5 puts 1 pixel in 370 more than 16 levels from the
		// median, so only its own spread keeps a large cell plain.
		{"light grain leaves a large page blank", fixtureURL(t, 1400, 1400, 0, fixtureNoise(5.5)), featureBlankness, 1},
		{"96 pixel side", fixtureURL(t, 96, 400, 0, fixtureStripes), featureSmallDimensions, .75},
		{"40 gray levels", fixtureURL(t, 256, 256, 0, func(x, y int) float64 { return 150 + fixtureStripes(x, y)*40/255 }), featureLowContrast, 1 - 40./255},
		{"flat image is all low contrast", fixtureURL(t, 256, 256, 0, fixtureFlat(128)), featureLowContrast, 1},
		{"32 pixel mark", fixtureURL(t, 256, 256, 0, fixtureSquare(32)), featureSparsity, 1 - 2./64},
		{"light mark on a dark page", fixtureURL(t, 256, 256, 0, func(x, y int) float64 { return 255 - fixtureSquare(32)(x, y) }), featureSparsity, 1 - 2./64},
		{"dark square on a light page", fixtureURL(t, 256, 256, 0, fixtureRect(170, 0, 255)), featureSparsity, 1 - 2*170.*170/256/256},
		{"light square on a dark page", fixtureURL(t, 256, 256, 0, fixtureRect(170, 200, 60)), featureSparsity, 1 - 2*170.*170/256/256},
		{"8 pixel mosaic", fixtureURL(t, 256, 256, 0, fixtureMosaic), featureBlockArtifacts, 1},
		// One shape steps in only one or two tiles.
		{"one dark disc is not a block grid", fixtureURL(t, 768, 768, 0, fixtureDisc(228, 264, 80, 30, 220)), featureBlockArtifacts, 0},
		{"one highlight is not a block grid", fixtureURL(t, 768, 768, 0, fixtureDisc(344, 344, 76, 255, 110)), featureBlockArtifacts, 0},
		// Grids of 4 and 2 pixels step at more than one offset of the 8-pixel grid.
		{"4-pixel checkerboard is not an 8-pixel grid", fixtureURL(t, 256, 256, 0, fixtureTones(func(x, y int) bool { return (x/4+y/4)%2 == 0 })), featureBlockArtifacts, 0},
		{"2-pixel checkerboard is not an 8-pixel grid", fixtureURL(t, 256, 256, 0, fixtureTones(func(x, y int) bool { return (x/2+y/2)%2 == 0 })), featureBlockArtifacts, 0},
		// An edge on the grid steps at one offset, but only on its own lines.
		{"one square on the 8-pixel grid is not a block grid", fixtureURL(t, 768, 768, 0, func(x, y int) float64 {
			if x >= 320 && x < 384 && y >= 320 && y < 384 {
				return 0
			}
			return 255
		}), featureBlockArtifacts, 0},
		// Blocks on under half of the image count in proportion: a quarter of it
		// is half of the floor.
		{"blocks on a quarter of the image", fixtureURL(t, 256, 256, 10, func(x, y int) float64 {
			if x < 128 && y < 128 {
				return fixtureSmooth(x, y)
			}
			return 128
		}), featureBlockArtifacts, .5},
		// Squares of 16 pixels step on every other line of the 8-pixel grid.
		{"16-pixel checkerboard is not an 8-pixel grid", fixtureURL(t, 256, 256, 0, fixtureTones(func(x, y int) bool { return (x/16+y/16)%2 == 0 })), featureBlockArtifacts, 0},
		{"bands 8 pixels wide are not blocks", fixtureURL(t, 256, 256, 0, fixtureTones(func(_, y int) bool { return y/8%2 == 0 })), featureBlockArtifacts, 0},
		// A highlight smaller than a cell scores its share of one.
		{"small spot", fixtureURL(t, 256, 256, 0, fixtureSpotAt(144, 144, 12, 60)), featureGlare, math.Pi * 12 * 12 / 1024},
		// Within a cell of the edge, a highlight counts in proportion to its
		// distance from it: a cell is 32 pixels here.
		{"highlight a pixel from the edge", fixtureURL(t, 256, 256, 0, fixtureBanner(1)), featureGlare, 1. / 32},
		{"highlight a cell from the edge", fixtureURL(t, 256, 256, 0, fixtureBanner(32)), featureGlare, 1},
		{"white cell in light gray", fixtureURL(t, 256, 256, 0, func(x, y int) float64 {
			if x/32 == 3 && y/32 == 3 {
				return 255
			}
			return 191
		}), featureGlare, (255. - 191) / 128},
		// The outer columns of cells have medians 7 cells apart.
		{"gradient of 120 levels", fixtureURL(t, 256, 256, 0, fixtureGradient(240, 120)), featureUnevenLighting, 120. * 7 * 32 / 255 / 128},
		{"every gray level once per row", fixtureURL(t, 256, 256, 0, func(x, _ int) float64 { return float64(x) }), featureGrayscaleEntropy, 1},
		{"two gray levels", fixtureURL(t, 256, 256, 0, fixtureStripes), featureGrayscaleEntropy, 1. / 8},
	} {
		t.Run(tc.name, func(t *testing.T) {
			got := fixtureScores(t, tc.url)
			if !got.known[tc.feature] || math.Abs(got.value[tc.feature]-tc.want) > .02 {
				t.Fatalf("score = %v (known %v), want %v", got.value[tc.feature], got.known[tc.feature], tc.want)
			}
		})
	}
	// The paragraph falls between the tiles spread over the page; the tiles for
	// sharpness find it in each region it covers.
	if got := fixtureScores(t, fixtureURL(t, 1240, 1754, 0, fixtureParagraph(300, 300, 900, 600))); !got.known[featureMixedSharpness] || got.value[featureMixedSharpness] > .05 {
		t.Fatalf("one paragraph: mixed sharpness %v (known %v)", got.value[featureMixedSharpness], got.known[featureMixedSharpness])
	}
}

func TestImageQualityFeaturesWithoutEnoughEvidence(t *testing.T) {
	tiny := fixtureURL(t, 8, 8, 0, fixtureStripes)
	for _, tc := range []struct {
		name    string
		url     string
		feature int
	}{
		{"flat image has no direction", fixtureURL(t, 256, 256, 0, fixtureFlat(128)), featureSkew},
		{"noise has no dominant direction", fixtureURL(t, 256, 256, 0, fixtureNoise(40)), featureSkew},
		{"too few pixels for uniformity", tiny, featureBlankness},
		{"too few pixels for the range", tiny, featureLowContrast},
		{"flat image has no foreground", fixtureURL(t, 256, 256, 0, fixtureFlat(128)), featureSparsity},
		{"ramp splits no foreground", fixtureURL(t, 256, 256, 0, func(x, _ int) float64 { return float64(x) }), featureSparsity},
		// Each tone holds half of the border, so neither is clearly the page.
		{"halves leave the background unclear", fixtureURL(t, 256, 256, 0, fixtureHalf(fixtureFlat(0), fixtureFlat(255))), featureSparsity},
		{"clean hatching has no smooth region", fixtureURL(t, 256, 256, 0, fixtureHatching), featureNoise},
		// Dots vary in every direction, like noise, but far more than their
		// Immerkær estimate explains.
		{"clean dots have no smooth region", fixtureURL(t, 256, 256, 0, func(x, y int) float64 { return float64(60 + 140*min(1, x%4/2+y%4/2)) }), featureNoise},
		// Fine patterns respond to Immerkær's mask like strong grain, but they
		// repeat instead of varying at random.
		{"one-pixel checkerboard has no smooth region", fixtureURL(t, 256, 256, 0, fixtureTones(func(x, y int) bool { return (x+y)%2 == 0 })), featureNoise},
		{"faint one-pixel checkerboard has no smooth region", fixtureURL(t, 256, 256, 0, func(x, y int) float64 { return float64(125 + (x+y)%2*6) }), featureNoise},
		{"dot screen has no smooth region", fixtureURL(t, 256, 256, 0, fixtureTones(func(x, y int) bool { return x%2 == 0 && y%2 == 0 })), featureNoise},
		{"two-pixel checkerboard has no smooth region", fixtureURL(t, 256, 256, 0, fixtureTones(func(x, y int) bool { return (x/2+y/2)%2 == 0 })), featureNoise},
		{"clipped image hides noise", fixtureURL(t, 256, 256, 0, fixtureStripes), featureNoise},
		{"too few blocks for noise", tiny, featureNoise},
		{"too few unclipped blocks", fixtureURL(t, 256, 256, 0, fixturePatch(fixtureNoise(8))), featureNoise},
		{"too few block boundaries", fixtureURL(t, 32, 32, 0, fixtureMosaic), featureBlockArtifacts},
		// 63 rows leave the tiles too short to compare rows, so the columns
		// alone cannot decide.
		{"too few row boundaries", fixtureURL(t, 256, 63, 0, fixtureColumns), featureBlockArtifacts},
		{"too little surrounding area", fixtureURL(t, 8, 64, 0, fixtureStripes), featureGlare},
		{"no background", fixtureURL(t, 256, 256, 0, func(x, y int) float64 { return float64((x*7919 + y*104729) % 256) }), featureUnevenLighting},
		{"too little background", fixtureURL(t, 256, 256, 0, func(x, y int) float64 {
			if x < 64 && y < 64 {
				return 200
			}
			return float64((x*7919 + y*104729) % 256)
		}), featureUnevenLighting},
		{"no detailed regions", fixtureURL(t, 256, 256, 0, fixtureFlat(128)), featureMixedSharpness},
		{"one detailed region", fixtureURL(t, 256, 256, 0, fixturePatch(fixtureStripes)), featureMixedSharpness},
		{"too few pixels for a histogram", tiny, featureGrayscaleEntropy},
	} {
		t.Run(tc.name, func(t *testing.T) {
			if got := fixtureScores(t, tc.url); got.known[tc.feature] {
				t.Fatalf("scored %v without enough evidence", got.value[tc.feature])
			}
		})
	}
	// One unknown score leaves the others on the same image measured.
	got := fixtureScores(t, tiny)
	if got.known[featureLowContrast] || !got.known[featureSmallDimensions] || got.value[featureSmallDimensions] != 1-8./384 {
		t.Fatalf("tiny image: low contrast known %v, small dimensions %v (known %v)",
			got.known[featureLowContrast], got.value[featureSmallDimensions], got.known[featureSmallDimensions])
	}
}

// The evidence key of each score is the config name at its index.
func TestImageFeatureIndexesFollowConfigNames(t *testing.T) {
	want := [imageFeatureCount]string{
		featureBlur: "blur", featureEdgeDensity: "edge_density", featureSkew: "skew", featureBlankness: "blankness",
		featureSmallDimensions: "small_dimensions", featureLowContrast: "low_contrast", featureSparsity: "sparsity",
		featureNoise: "noise", featureBlockArtifacts: "block_artifacts", featureGlare: "glare",
		featureUnevenLighting: "uneven_lighting", featureMixedSharpness: "mixed_sharpness", featureGrayscaleEntropy: "grayscale_entropy",
	}
	if got := config.ImageFeatureNames(); !slices.Equal(got, want[:]) {
		t.Fatalf("config names %v, extractor indexes %v", got, want)
	}
}

func TestImageQualityFeaturesAggregatePerFeature(t *testing.T) {
	tiny := fixtureURL(t, 8, 8, 0, fixtureStripes)
	faded := fixtureURL(t, 384, 384, 0, func(x, y int) float64 { return 150 + fixtureStripes(x, y)*40/255 })
	small, large := fixtureScores(t, tiny), fixtureScores(t, faded)
	// The tiny image has only the scores without a pixel floor, and its small
	// dimensions beat the faded image's measured zero.
	if small.known != fixtureFloorFree || !large.known[featureLowContrast] || large.value[featureSmallDimensions] != 0 {
		t.Fatalf("fixtures: tiny %+v, faded %+v", small, large)
	}
	want := large
	for feature, known := range fixtureFloorFree {
		if known {
			want.value[feature] = max(small.value[feature], large.value[feature])
		}
	}
	for _, images := range [][]string{
		{tiny, faded},
		{faded, tiny},
		{"", tiny, "data:image/png;base64,broken", faded},
	} {
		if got := aggregateImageFeatures(t.Context(), images); got != want {
			t.Fatalf("%d images: got %+v, want %+v", len(images), got, want)
		}
	}

	if got := aggregateImageFeatures(t.Context(), []string{"", "data:image/png;base64,broken"}); got != (imageFeatures{}) {
		t.Fatalf("no scorable image: %+v", got)
	}
	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	if got := aggregateImageFeatures(ctx, []string{faded}); got != (imageFeatures{}) {
		t.Fatalf("canceled: %+v", got)
	}
}

// Photos and scans arrive far larger than the 384-pixel reduced image. The
// histogram, the grid cells and the tiles read full-resolution pixels, so the
// same texture scores the same small and large; reducing would gray thin
// strokes, average noise away and hide the JPEG grid.
func TestImageQualityFeaturesKeepTheirScaleOnLargeImages(t *testing.T) {
	const w, h = 1700, 1100
	for _, tc := range []struct {
		name        string
		feature     int
		jpegQuality int
		small       func(int, int) float64
		large       func(int, int) float64
	}{
		{"thin black strokes are full contrast", featureLowContrast, 0, fixtureStrokes(0, 255), fixtureStrokes(0, 255)},
		{"faded strokes", featureLowContrast, 0, fixtureStrokes(150, 190), fixtureStrokes(150, 190)},
		{"noise", featureNoise, 0, fixtureNoise(12), fixtureNoise(12)},
		{"JPEG blocks", featureBlockArtifacts, 10, fixtureSmooth, fixtureSmooth},
		{"half out of focus", featureMixedSharpness, 0, fixtureSoftFrom(128), fixtureSoftFrom(w / 2)},
		{"tilted lines", featureSkew, 0, fixtureWave(30), fixtureWave(30)},
		{"faint rules are marks", featureBlankness, 0, fixtureFaintRules, fixtureFaintRules},
		{"faded strokes are marks", featureBlankness, 0, fixtureStrokes(150, 190), fixtureStrokes(150, 190)},
		{"thin strokes cover the same share", featureSparsity, 0, fixtureStrokes(0, 255), fixtureStrokes(0, 255)},
		{"thin strokes have two gray levels", featureGrayscaleEntropy, 0, fixtureStrokes(0, 255), fixtureStrokes(0, 255)},
		{"thin strokes on evenly lit paper", featureUnevenLighting, 0, fixtureStrokes(0, 255), fixtureStrokes(0, 255)},
		{"thin strokes on white paper are not glare", featureGlare, 0, fixtureStrokes(0, 255), fixtureStrokes(0, 255)},
	} {
		t.Run(tc.name, func(t *testing.T) {
			small := fixtureScores(t, fixtureURL(t, 256, 256, tc.jpegQuality, tc.small))
			large := fixtureScores(t, fixtureURL(t, w, h, tc.jpegQuality, tc.large))
			if !small.known[tc.feature] || !large.known[tc.feature] || math.Abs(small.value[tc.feature]-large.value[tc.feature]) > .02 {
				t.Fatalf("256×256 scores %v (known %v), %d×%d %v (known %v)", small.value[tc.feature], small.known[tc.feature],
					w, h, large.value[tc.feature], large.known[tc.feature])
			}
		})
	}
	// The tiles spread over the whole image, so a soft right edge counts.
	if got := fixtureScores(t, fixtureURL(t, w, h, 0, fixtureSoftFrom(w*3/4))); !got.known[featureMixedSharpness] || got.value[featureMixedSharpness] < .5 {
		t.Fatalf("soft right quarter: mixed sharpness %v (known %v)", got.value[featureMixedSharpness], got.known[featureMixedSharpness])
	}
}

// Decoders return paletted pixels for 1-bit scans and quantized screenshots,
// 16-bit gray, alpha, CMYK and subsampled YCbCr. The same gray page scores the
// same in each, and transparent pixels read as white paper.
func TestImageQualityFeaturesReadEveryPixelLayout(t *testing.T) {
	r := image.Rect(0, 0, 1000, 700)
	grays := make(color.Palette, 256)
	for v := range grays {
		grays[v] = color.Gray{Y: uint8(v)}
	}
	gray, gray16, paletted := image.NewGray(r), image.NewGray16(r), image.NewPaletted(r, grays)
	rgba, nrgba, cmyk := image.NewRGBA(r), image.NewNRGBA(r), image.NewCMYK(r)
	ycbcr := image.NewYCbCr(r, image.YCbCrSubsampleRatio420)
	for i := range ycbcr.Cb {
		ycbcr.Cb[i], ycbcr.Cr[i] = 128, 128
	}
	text, grain := fixtureStrokes(40, 200), fixtureNoise(6)
	for y := range r.Dy() {
		for x := range r.Dx() {
			v := uint8(255)
			if x >= 100 {
				// Lines of text with blank paper between them.
				ink := 200.
				if y%40 < 20 {
					ink = text(x, y)
				}
				v = uint8(min(255, max(0, math.Round(ink+grain(x, y)-128))))
			}
			gray.SetGray(x, y, color.Gray{Y: v})
			gray16.SetGray16(x, y, color.Gray16{Y: uint16(v) * 0x101})
			paletted.SetColorIndex(x, y, v)
			rgba.SetRGBA(x, y, color.RGBA{R: v, G: v, B: v, A: 255})
			if v < 255 {
				nrgba.SetNRGBA(x, y, color.NRGBA{R: v, G: v, B: v, A: 255})
			}
			cmyk.SetCMYK(x, y, color.CMYK{K: 255 - v})
			ycbcr.Y[ycbcr.YOffset(x, y)] = v
		}
	}
	want, ok := measureImageFeatures(t.Context(), gray)
	if !ok || !want.known[featureNoise] || !want.known[featureMixedSharpness] || !want.known[featureUnevenLighting] {
		t.Fatalf("reference page: %+v", want)
	}
	for name, im := range map[string]image.Image{
		"16-bit gray": gray16, "paletted": paletted, "RGBA": rgba, "transparent margin": nrgba, "CMYK": cmyk, "YCbCr 4:2:0": ycbcr,
	} {
		if got, ok := measureImageFeatures(t.Context(), im); !ok || got != want {
			t.Errorf("%s: %+v, want %+v", name, got, want)
		}
	}
}

// Requests carry icons, banners and long screenshots. Every size from the 3×3
// minimum scores within [0, 1], and only images under 256 pixels lose the
// scores with a pixel floor.
func TestImageQualityFeaturesOnExtremeSizes(t *testing.T) {
	for _, size := range [][2]int{{3, 3}, {15, 17}, {16, 16}, {3, 4000}, {4000, 3}, {20, 1000}, {1000, 20}, {385, 9}, {1023, 767}} {
		for _, content := range []func(int, int) float64{fixtureNoise(30), fixtureStripes} {
			w, h := size[0], size[1]
			got := fixtureScores(t, fixtureURL(t, w, h, 0, content))
			for feature, known := range got.known {
				if v := got.value[feature]; known && !(v >= 0 && v <= 1) {
					t.Fatalf("%d×%d: %s = %v", w, h, config.ImageFeatureNames()[feature], v)
				}
			}
			if floored := w*h < featureMinSamples; floored && got.known != fixtureFloorFree || !floored && !got.known[featureLowContrast] {
				t.Fatalf("%d×%d: known %v", w, h, got.known)
			}
		}
	}
}

// Moving a page by a pixel, or cropping one off, changes nothing about its
// quality. Scores must not depend on where content falls against the sampled
// rows, the grid cells or the 8-pixel tiles.
func TestImageQualityFeaturesIgnoreWherePatternsFall(t *testing.T) {
	all := []int(nil)
	litText := func(x, y int) float64 {
		return fixtureStrokes(40, 255)(x, y) * (240 - 120*float64(x)/255) / 255
	}
	jpegWhole, jpegCropped := fixtureCroppedJPEG(t)
	for _, tc := range []struct {
		name     string
		a, b     string
		features []int
	}{
		// A 768-pixel page is reduced 2×2, so the rules fall on the first or
		// the second row of each box.
		{"ruled page one row lower", fixtureURL(t, 768, 768, 0, fixtureRuled(16, 0)), fixtureURL(t, 768, 768, 0, fixtureRuled(16, 1)), all},
		// One rule across each 256-pixel cell: on a cell's first row or its
		// second, every cell holds a rule.
		{"rule across each cell one row lower", fixtureURL(t, 2048, 2048, 0, fixtureRuled(256, 0)), fixtureURL(t, 2048, 2048, 0, fixtureRuled(256, 1)), all},
		{
			"line down each cell one column over", fixtureURL(t, 2048, 2048, 0, fixtureTransposed(fixtureRuled(256, 0))),
			fixtureURL(t, 2048, 2048, 0, fixtureTransposed(fixtureRuled(256, 1))), all,
		},
		// Two lines of the paragraph reach the tiles spread over the page; four
		// pixels more of the scan, and its text lines miss them.
		{
			"paragraph cropped by four pixels", fixtureURL(t, 1240, 1754, 0, fixtureParagraph(300, 262, 900, 562)),
			fixturePNG(t, fixtureGray(1244, 1758, fixtureParagraph(304, 266, 904, 566)).SubImage(image.Rect(4, 4, 1244, 1758))), all,
		},
		// Squares of 16 pixels step on every other line of the 8-pixel grid.
		{
			"16-pixel checkerboard one pixel over", fixtureURL(t, 256, 256, 0, fixtureTones(func(x, y int) bool { return (x/16+y/16)%2 == 0 })),
			fixtureURL(t, 256, 256, 0, fixtureTones(func(x, y int) bool { return ((x+1)/16+(y+1)/16)%2 == 0 })), all,
		},
		{
			"16-pixel checkerboard seven pixels over", fixtureURL(t, 256, 256, 0, fixtureTones(func(x, y int) bool { return (x/16+y/16)%2 == 0 })),
			fixtureURL(t, 256, 256, 0, fixtureTones(func(x, y int) bool { return ((x+7)/16+(y+7)/16)%2 == 0 })), all,
		},
		// The same decoded JPEG, one row shorter.
		{
			"JPEG cropped from 74 to 73 rows", fixturePNG(t, fixtureDecodedJPEG(t, 256, 74, 10, fixtureSmooth).SubImage(image.Rect(0, 0, 256, 74))),
			fixturePNG(t, fixtureDecodedJPEG(t, 256, 74, 10, fixtureSmooth).SubImage(image.Rect(0, 0, 256, 73))),
			[]int{featureBlockArtifacts},
		},
		// The edge between the halves falls between two tiles, then inside them.
		{
			"edge between two tones one pixel over", fixtureURL(t, 256, 256, 0, fixtureHalf(fixtureFlat(40), fixtureFlat(220))),
			fixtureURL(t, 256, 256, 0, fixtureShift(fixtureHalf(fixtureFlat(40), fixtureFlat(220)), 1, 0)), all,
		},
		// Text lines and a disc step on a few lines of some offsets, which
		// change as they move.
		{"text 16 pixels over", fixtureURL(t, 256, 256, 0, fixtureColumnText), fixtureURL(t, 256, 256, 0, fixtureShift(fixtureColumnText, -16, -16)), []int{featureBlockArtifacts}},
		{"highlight 7 pixels over", fixtureURL(t, 256, 256, 0, fixtureDisc(128, 128, 25, 255, 110)), fixtureURL(t, 256, 256, 0, fixtureDisc(121, 121, 25, 255, 110)), all},
		{"highlight one pixel from the edge", fixtureURL(t, 256, 256, 0, fixtureBanner(0)), fixtureURL(t, 256, 256, 0, fixtureBanner(1)), all},
		{"rule every other cell one row lower", fixtureURL(t, 256, 256, 0, fixtureRuled(64, 32)), fixtureURL(t, 256, 256, 0, fixtureRuled(64, 33)), all},
		// The 32-pixel squares line up with the 8×8 grid of a 256-pixel image.
		{"checkerboard one pixel over", fixtureURL(t, 256, 256, 0, fixtureChecker(32)), fixtureURL(t, 256, 256, 0, fixtureShift(fixtureChecker(32), 1, 1)), all},
		{"spot one pixel over", fixtureURL(t, 256, 256, 0, fixtureSpotAt(128, 128, 12, 60)), fixtureURL(t, 256, 256, 0, fixtureSpotAt(129, 129, 12, 60)), all},
		// Between four cells or inside one, the same highlight is the same glare.
		{"spot half a cell over", fixtureURL(t, 256, 256, 0, fixtureSpotAt(128, 128, 12, 60)), fixtureURL(t, 256, 256, 0, fixtureSpotAt(144, 144, 12, 60)), []int{featureGlare}},
		{"lit text one pixel over", fixtureURL(t, 256, 256, 0, litText), fixtureURL(t, 256, 256, 0, fixtureShift(litText, 1, 1)), all},
		{"grainy text one row shorter", fixtureURL(t, 256, 256, 0, fixtureGrainyText()), fixtureURL(t, 256, 255, 0, fixtureGrainyText()), all},
		{"tilted lines one pixel over", fixtureURL(t, 256, 256, 0, fixtureWave(30)), fixtureURL(t, 256, 256, 0, fixtureShift(fixtureWave(30), 1, 1)), all},
		{"JPEG cropped by a row and a column", jpegWhole, jpegCropped, all},
	} {
		t.Run(tc.name, func(t *testing.T) {
			a, b := fixtureScores(t, tc.a), fixtureScores(t, tc.b)
			features := tc.features
			if features == nil {
				for feature := range imageFeatureCount {
					features = append(features, feature)
				}
			}
			for _, feature := range features {
				if a.known[feature] != b.known[feature] || math.Abs(a.value[feature]-b.value[feature]) > .05 {
					t.Errorf("%s: %v (known %v), then %v (known %v)", config.ImageFeatureNames()[feature],
						a.value[feature], a.known[feature], b.value[feature], b.known[feature])
				}
			}
		})
	}
}

// fixtureCancelAtEnd cancels its context when its last pixel is read.
type fixtureCancelAtEnd struct {
	*image.Gray
	cancel context.CancelFunc
}

func (im fixtureCancelAtEnd) RGBA64At(x, y int) color.RGBA64 {
	if r := im.Rect; x == r.Max.X-1 && y == r.Max.Y-1 {
		im.cancel()
	}
	return im.Gray.RGBA64At(x, y)
}

func (im fixtureCancelAtEnd) At(x, y int) color.Color { return im.RGBA64At(x, y) }

// An image canceled while it is read reports failure, whatever its size.
func TestImageFeaturesFailWhenCanceledOnTheLastPixel(t *testing.T) {
	for _, side := range []int{8, 256} {
		ctx, cancel := context.WithCancel(t.Context())
		im := fixtureCancelAtEnd{Gray: fixtureGray(side, side, fixtureStripes), cancel: cancel}
		if got, ok := measureImageFeatures(ctx, im); ok {
			t.Errorf("%d×%d: scored %+v after cancellation", side, side, got)
		}
		cancel()
	}
}
