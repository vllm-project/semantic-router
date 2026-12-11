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
	im := image.NewGray(image.Rect(0, 0, w, h))
	for y := range h {
		for x := range w {
			im.SetGray(x, y, color.Gray{Y: uint8(min(255, max(0, math.Round(pixel(x, y)))))})
		}
	}
	var buf bytes.Buffer
	format := "png"
	err := png.Encode(&buf, im)
	if jpegQuality > 0 {
		buf.Reset()
		format = "jpeg"
		err = jpeg.Encode(&buf, im, &jpeg.Options{Quality: jpegQuality})
	}
	if err != nil {
		t.Fatal(err)
	}
	return "data:image/" + format + ";base64," + base64.StdEncoding.EncodeToString(buf.Bytes())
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
	return func(x, y int) float64 {
		if (x-128)*(x-128)+(y-128)*(y-128) < 24*24 {
			return 255
		}
		return background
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
		{"noise", featureNoise, fixtureURL(t, 256, 256, 0, fixtureNoise(4)), fixtureURL(t, 256, 256, 0, fixtureNoise(12))},
		// Strong grain clips some pixels of every block on bright paper.
		{"noise on bright paper", featureNoise, fixtureURL(t, 256, 256, 0, fixtureBright(fixtureNoise(4))), fixtureURL(t, 256, 256, 0, fixtureBright(fixtureNoise(20)))},
		{"block artifacts", featureBlockArtifacts, fixtureURL(t, 256, 256, 0, fixtureSmooth), fixtureURL(t, 256, 256, 10, fixtureSmooth)},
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
		{"large image is not small", fixtureURL(t, 384, 400, 0, fixtureStripes), featureSmallDimensions, 0},
		{"black and white is full contrast", fixtureURL(t, 256, 256, 0, fixtureStripes), featureLowContrast, 0},
		{"one dark mark is full contrast", fixtureURL(t, 256, 256, 0, fixtureSquare(16)), featureLowContrast, 0},
		{"half black has no sparsity", fixtureURL(t, 256, 256, 0, fixtureStripes), featureSparsity, 0},
		{"mid gray has no noise", fixtureURL(t, 256, 256, 0, fixtureFlat(128)), featureNoise, 0},
		{"unit ramp has no blocks", fixtureURL(t, 256, 256, 0, func(x, _ int) float64 { return float64(x) }), featureBlockArtifacts, 0},
		// Text lines on an 8-pixel pitch, as in a code editor, repeat one way only.
		{"rows every 8 pixels are not blocks", fixtureURL(t, 256, 256, 0, func(x, y int) float64 {
			if y%8 == 0 {
				return 30
			}
			return fixtureSmooth(x, 0)
		}), featureBlockArtifacts, 0},
		{"white page has no glare", fixtureURL(t, 256, 256, 0, func(_, y int) float64 { return float64(255 * min(1, y%16)) }), featureGlare, 0},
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
		{"96 pixel side", fixtureURL(t, 96, 400, 0, fixtureStripes), featureSmallDimensions, .75},
		{"40 gray levels", fixtureURL(t, 256, 256, 0, func(x, y int) float64 { return 150 + fixtureStripes(x, y)*40/255 }), featureLowContrast, 1 - 40./255},
		{"flat image is all low contrast", fixtureURL(t, 256, 256, 0, fixtureFlat(128)), featureLowContrast, 1},
		{"32 pixel mark", fixtureURL(t, 256, 256, 0, fixtureSquare(32)), featureSparsity, 1 - 2./64},
		// Immerkær's mask responds with 16 times a one-pixel checkerboard's amplitude.
		{"checkerboard of ±3", fixtureURL(t, 256, 256, 0, func(x, y int) float64 { return float64(125 + (x+y)%2*6) }), featureNoise, math.Sqrt(math.Pi/2) / 6 * 16 * 3 / 16},
		{"8 pixel mosaic", fixtureURL(t, 256, 256, 0, fixtureMosaic), featureBlockArtifacts, 1},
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
		{"clipped image hides noise", fixtureURL(t, 256, 256, 0, fixtureStripes), featureNoise},
		{"too few blocks for noise", tiny, featureNoise},
		{"too few unclipped blocks", fixtureURL(t, 256, 256, 0, fixturePatch(fixtureNoise(8))), featureNoise},
		{"too few block boundaries", fixtureURL(t, 32, 32, 0, fixtureMosaic), featureBlockArtifacts},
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
// contrast histogram and the tiles read full-resolution pixels, so the same
// texture scores the same small and large; reducing would gray thin strokes,
// average noise away and hide the JPEG grid.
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
				v = uint8(min(255, max(0, math.Round(text(x, y)+grain(x, y)-128))))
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
