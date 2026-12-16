package extproc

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
	"strings"
	"testing"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routing"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routing/parity"
)

const imageFeatureRoutingRecipe = `
    projections:
      scores:
        - name: layout-score
          method: weighted_sum
          inputs: [{type: image_features, name: edge_density, weight: 1, value_source: raw}]
      mappings:
        - name: layout-band
          source: layout-score
          outputs: [{name: dense, gte: 0.5}, {name: simple, lt: 0.5}]
`

func TestImageFeatureRoutingSessionSelectsVisionModel(t *testing.T) {
	on, off := imageFeatureRecorders(t, imageFeatureRoutingRecipe, `
      - name: dense-image
        priority: 70
        rules: {type: projection, name: dense, on_unknown: no_match}
        modelRefs: [{model: general-large}]
      - name: simple-image
        priority: 60
        rules: {type: projection, name: simple, on_unknown: no_match}
        modelRefs: [{model: general-small}]
`)
	runImageRoutingCases(t, []imageRoutingCase{
		{"simple", [][]string{{imageRoutingTestURL(t, false)}}, "general-small", "simple-image", on},
		{"dense", [][]string{{imageRoutingTestURL(t, true)}}, "general-large", "dense-image", on},
		{"unavailable", [][]string{{"https://example.com/image.png"}}, "general-small", "image-fallback", on},
		{"disabled", [][]string{{imageRoutingTestURL(t, true)}}, "general-small", "image-fallback", off},
	})
}

const lowContrastRoutingRecipe = `
    projections:
      scores:
        - name: contrast-score
          method: weighted_sum
          inputs: [{type: image_features, name: low_contrast, weight: 1, value_source: raw}]
      mappings:
        - name: contrast-band
          source: contrast-score
          outputs: [{name: faded, gte: 0.5}, {name: clear, lt: 0.5}]
`

func TestImageFeatureRoutingSendsFadedScansToLargerModel(t *testing.T) {
	on, off := imageFeatureRecorders(t, lowContrastRoutingRecipe, `
      - name: faded-scan
        priority: 70
        rules: {type: projection, name: faded, on_unknown: no_match}
        modelRefs: [{model: general-large}]
      - name: clear-scan
        priority: 60
        rules: {type: projection, name: clear, on_unknown: no_match}
        modelRefs: [{model: general-small}]
`)
	clear, faded := imageRoutingScanURL(t, 256, 0, 255), imageRoutingScanURL(t, 256, 150, 190)
	runImageRoutingCases(t, []imageRoutingCase{
		{"clear", [][]string{{clear}}, "general-small", "clear-scan", on},
		{"faded", [][]string{{faded}}, "general-large", "faded-scan", on},
		// Moving thin rules down one row changes nothing about the page.
		{"ruled page", [][]string{{imageRoutingRuledURL(t, 768, 16, 0)}}, "general-small", "clear-scan", on},
		{"ruled page one row lower", [][]string{{imageRoutingRuledURL(t, 768, 16, 1)}}, "general-small", "clear-scan", on},
		// The most faded image of the turn decides, and one that cannot be read
		// does not hide the others.
		{"clear and faded", [][]string{{clear, faded}}, "general-large", "faded-scan", on},
		{"remote and faded", [][]string{{"https://example.com/scan.png", faded}}, "general-large", "faded-scan", on},
		// Only the current turn's images count.
		{"faded earlier in the chat", [][]string{{faded}, {clear}}, "general-small", "clear-scan", on},
		// An 8×8 image has other scores but too few pixels for contrast.
		{"too small to measure", [][]string{{imageRoutingScanURL(t, 8, 150, 190)}}, "general-small", "image-fallback", on},
		{"disabled", [][]string{{faded}}, "general-small", "image-fallback", off},
	})
}

const blanknessRoutingRecipe = `
    projections:
      scores:
        - name: blank-score
          method: weighted_sum
          inputs: [{type: image_features, name: blankness, weight: 1, value_source: raw}]
      mappings:
        - name: blank-band
          source: blank-score
          outputs: [{name: blank, gte: 0.5}, {name: marked, lt: 0.5}]
`

// A rule across each cell of a large page marks every cell, whichever row of
// the cell it is on.
func TestImageFeatureRoutingKeepsRuledPagesMarked(t *testing.T) {
	on, _ := imageFeatureRecorders(t, blanknessRoutingRecipe, `
      - name: blank-page
        priority: 70
        rules: {type: projection, name: blank, on_unknown: no_match}
        modelRefs: [{model: general-large}]
      - name: marked-page
        priority: 60
        rules: {type: projection, name: marked, on_unknown: no_match}
        modelRefs: [{model: general-small}]
`)
	runImageRoutingCases(t, []imageRoutingCase{
		{"blank page", [][]string{{imageRoutingPageURL(t, 256, func(int, int) uint8 { return 230 })}}, "general-large", "blank-page", on},
		{"ruled page", [][]string{{imageRoutingRuledURL(t, 2048, 256, 0)}}, "general-small", "marked-page", on},
		{"ruled page one row lower", [][]string{{imageRoutingRuledURL(t, 2048, 256, 1)}}, "general-small", "marked-page", on},
	})
}

const noiseRoutingRecipe = `
    projections:
      scores:
        - name: noise-score
          method: weighted_sum
          inputs: [{type: image_features, name: noise, weight: 1, value_source: raw}]
      mappings:
        - name: noise-band
          source: noise-score
          outputs: [{name: noisy, gte: 0.5}, {name: clean, lt: 0.5}]
`

// A fine checkerboard repeats rather than varying at random, and it has no
// smooth region, so noise is unknown and the image fallback decides.
func TestImageFeatureRoutingSendsFinePatternsToTheFallback(t *testing.T) {
	on, _ := imageFeatureRecorders(t, noiseRoutingRecipe, `
      - name: noisy-scan
        priority: 70
        rules: {type: projection, name: noisy, on_unknown: no_match}
        modelRefs: [{model: general-large}]
      - name: clean-scan
        priority: 60
        rules: {type: projection, name: clean, on_unknown: no_match}
        modelRefs: [{model: general-small}]
`)
	grain := rand.New(rand.NewPCG(8132, 24))
	runImageRoutingCases(t, []imageRoutingCase{
		{"grainy page", [][]string{{imageRoutingPageURL(t, 256, func(int, int) uint8 {
			return uint8(min(255, max(0, math.Round(128+24*grain.NormFloat64()))))
		})}}, "general-large", "noisy-scan", on},
		{"plain page", [][]string{{imageRoutingPageURL(t, 256, func(int, int) uint8 { return 128 })}}, "general-small", "clean-scan", on},
		{
			"one-pixel checkerboard",
			[][]string{{imageRoutingPageURL(t, 256, func(x, y int) uint8 { return uint8(40 + 160*((x+y)%2)) })}},
			"general-small", "image-fallback", on,
		},
	})
}

const glareRoutingRecipe = `
    projections:
      scores:
        - name: glare-score
          method: weighted_sum
          inputs: [{type: image_features, name: glare, weight: 1, value_source: raw}]
      mappings:
        - name: glare-band
          source: glare-score
          outputs: [{name: glare, gte: 0.5}, {name: glare-free, lt: 0.5}]
`

// A highlight touching the image's edge and the same highlight a pixel away
// from it take the same route; well inside the image it is glare.
func TestImageFeatureRoutingTreatsHighlightsAtTheEdgeAlike(t *testing.T) {
	on, _ := imageFeatureRecorders(t, glareRoutingRecipe, `
      - name: glare-photo
        priority: 70
        rules: {type: projection, name: glare, on_unknown: no_match}
        modelRefs: [{model: general-large}]
      - name: plain-photo
        priority: 60
        rules: {type: projection, name: glare-free, on_unknown: no_match}
        modelRefs: [{model: general-small}]
`)
	banner := func(top int) string {
		return imageRoutingPageURL(t, 256, func(x, y int) uint8 {
			if y >= top && y < 85 && x > 64 && x < 192 {
				return 255
			}
			return 90
		})
	}
	runImageRoutingCases(t, []imageRoutingCase{
		{"highlight inside the image", [][]string{{banner(32)}}, "general-large", "glare-photo", on},
		{"highlight touching the edge", [][]string{{banner(0)}}, "general-small", "plain-photo", on},
		{"highlight a pixel from the edge", [][]string{{banner(1)}}, "general-small", "plain-photo", on},
	})
}

const sharpnessRoutingRecipe = `
    projections:
      scores:
        - name: focus-score
          method: weighted_sum
          inputs: [{type: image_features, name: mixed_sharpness, weight: 1, value_source: raw}]
      mappings:
        - name: focus-band
          source: focus-score
          outputs: [{name: uneven-focus, gte: 0.5}, {name: even-focus, lt: 0.5}]
`

// One paragraph on a page has a sharpness wherever its lines fall against
// the tiles, so the page and the same scan cropped by four pixels take the
// same route.
func TestImageFeatureRoutingMeasuresSharpnessWhereTheTextIs(t *testing.T) {
	on, _ := imageFeatureRecorders(t, sharpnessRoutingRecipe, `
      - name: uneven-scan
        priority: 70
        rules: {type: projection, name: uneven-focus, on_unknown: no_match}
        modelRefs: [{model: general-large}]
      - name: even-scan
        priority: 60
        rules: {type: projection, name: even-focus, on_unknown: no_match}
        modelRefs: [{model: general-small}]
`)
	paragraph := func(crop int) string {
		return imageRoutingImageURL(t, 1240, 1754, func(x, y int) uint8 {
			x, y = x+crop, y+crop
			if x >= 300+crop && x < 900+crop && y >= 262+crop && y < 562+crop && y%28 >= 3 && y%28 < 14 && x%9 < 2 {
				return 30
			}
			return 245
		})
	}
	runImageRoutingCases(t, []imageRoutingCase{
		{"paragraph", [][]string{{paragraph(0)}}, "general-small", "even-scan", on},
		{"paragraph cropped by four pixels", [][]string{{paragraph(4)}}, "general-small", "even-scan", on},
	})
}

const blockRoutingRecipe = `
    projections:
      scores:
        - name: block-score
          method: weighted_sum
          inputs: [{type: image_features, name: block_artifacts, weight: 1, value_source: raw}]
      mappings:
        - name: block-band
          source: block-score
          outputs: [{name: blocky, gte: 0.5}, {name: unblocked, lt: 0.5}]
`

// A 16-pixel checkerboard steps on every other line of the 8-pixel grid,
// wherever it starts, while a JPEG steps on all of them.
func TestImageFeatureRoutingTellsCheckerboardsFromJPEGBlocks(t *testing.T) {
	on, _ := imageFeatureRecorders(t, blockRoutingRecipe, `
      - name: blocky-scan
        priority: 70
        rules: {type: projection, name: blocky, on_unknown: no_match}
        modelRefs: [{model: general-large}]
      - name: clean-scan
        priority: 60
        rules: {type: projection, name: unblocked, on_unknown: no_match}
        modelRefs: [{model: general-small}]
`)
	checkerboard := func(shift int) string {
		return imageRoutingPageURL(t, 256, func(x, y int) uint8 {
			if ((x+shift)/16+(y+shift)/16)%2 == 0 {
				return 40
			}
			return 200
		})
	}
	shading := imageRoutingJPEGURL(t, 256, 10, func(x, y int) uint8 {
		return uint8(128 + 100*math.Sin(float64(x)/9+float64(y)/14))
	})
	runImageRoutingCases(t, []imageRoutingCase{
		{"heavily compressed shading", [][]string{{shading}}, "general-large", "blocky-scan", on},
		{"compressed shading cropped to 74 rows", [][]string{{imageRoutingCroppedJPEGURL(t, 74)}}, "general-large", "blocky-scan", on},
		{"compressed shading cropped to 73 rows", [][]string{{imageRoutingCroppedJPEGURL(t, 73)}}, "general-large", "blocky-scan", on},
		{"16-pixel checkerboard", [][]string{{checkerboard(0)}}, "general-small", "clean-scan", on},
		{"16-pixel checkerboard one pixel over", [][]string{{checkerboard(1)}}, "general-small", "clean-scan", on},
	})
}

// imageFeatureRecorders returns routers with and without the recipe and its
// decisions. Both send any other image to general-small.
func imageFeatureRecorders(t *testing.T, recipe, decisions string) (on, off *parity.Recorder) {
	t.Helper()
	corpus, _ := loadParityCorpus(t)
	baseline := strings.Replace(string(corpus.Config), "    signals:\n", "    signals:\n      input_modality: [{name: has-image, modality: image}]\n", 1)
	baseline = strings.Replace(baseline, "    decisions:\n", `    decisions:
      - name: image-fallback
        priority: 50
        rules: {type: input_modality, name: has-image}
        modelRefs: [{model: general-small}]
`, 1)
	enabled := strings.Replace(baseline, "    decisions:\n", recipe+"    decisions:"+decisions, 1)
	newRecorder := func(raw string) *parity.Recorder {
		t.Helper()
		cfg, err := config.ParseYAMLBytes([]byte(raw))
		if err != nil {
			t.Fatal(err)
		}
		return parity.NewRecorder(newParityRouter(t, cfg), routing.DefaultOptions)
	}
	return newRecorder(enabled), newRecorder(baseline)
}

// imageRoutingCase sends each of turns as a user message with those images,
// with an assistant reply between turns; the last is the current turn.
type imageRoutingCase struct {
	name            string
	turns           [][]string
	model, decision string
	recorder        *parity.Recorder
}

func runImageRoutingCases(t *testing.T, cases []imageRoutingCase) {
	t.Helper()
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			var messages []string
			for i, urls := range tc.turns {
				if i > 0 {
					messages = append(messages, `{"role":"assistant","content":"Image description"}`)
				}
				parts := []string{`{"type":"text","text":"Describe this image"}`}
				for _, url := range urls {
					parts = append(parts, `{"type":"image_url","image_url":{"url":"`+url+`"}}`)
				}
				messages = append(messages, `{"role":"user","content":[`+strings.Join(parts, ",")+`]}`)
			}
			body := `{"model":"vllm-sr/auto","messages":[` + strings.Join(messages, ",") + `,{"role":"system","content":"Use a concise answer."}]}`
			record := tc.recorder.Run(context.Background(), parity.Case{
				Name:     tc.name,
				Request:  parity.CaseRequest{Method: "POST", Path: "/v1/chat/completions", Body: body, Headers: [][]string{{"content-type", "application/json"}}},
				Upstream: &parity.Upstream{Status: 200, Headers: [][]string{{"content-type", "application/json"}}, Body: `{"choices":[{"message":{"role":"assistant","content":"Image description"},"finish_reason":"stop"}]}`},
			})
			if record.Error != "" || record.Evidence.Model != tc.model || record.Evidence.Decision != tc.decision {
				t.Fatalf("error=%q model=%q decision=%q; want %q, %q", record.Error, record.Evidence.Model, record.Evidence.Decision, tc.model, tc.decision)
			}
		})
	}
}

func imageRoutingTestURL(t *testing.T, dense bool) string {
	t.Helper()
	im := image.NewGray(image.Rect(0, 0, 256, 256))
	for y := range 256 {
		for x := range 256 {
			v := x / 128
			if dense {
				v = x % 2
			}
			im.SetGray(x, y, color.Gray{Y: uint8(v * 255)})
		}
	}
	var buf bytes.Buffer
	if err := png.Encode(&buf, im); err != nil {
		t.Fatal(err)
	}
	return "data:image/png;base64," + base64.StdEncoding.EncodeToString(buf.Bytes())
}

// imageRoutingScanURL draws short text-like lines in the ink shade on paper.
func imageRoutingScanURL(t *testing.T, side int, ink, paper uint8) string {
	t.Helper()
	return imageRoutingPageURL(t, side, func(x, y int) uint8 {
		if y%8 < 2 && x%6 < 3 {
			return ink
		}
		return paper
	})
}

// imageRoutingRuledURL draws a one-pixel rule on every pitch-th row of a
// square page, starting at row.
func imageRoutingRuledURL(t *testing.T, side, pitch, row int) string {
	t.Helper()
	return imageRoutingPageURL(t, side, func(_, y int) uint8 {
		if y%pitch == row {
			return 40
		}
		return 230
	})
}

func imageRoutingPageURL(t *testing.T, side int, pixel func(x, y int) uint8) string {
	t.Helper()
	return imageRoutingImageURL(t, side, side, pixel)
}

// imageRoutingCroppedJPEGURL compresses 256×74 shading as a quality 10 JPEG,
// decodes it and keeps its first rows, saved without further loss.
func imageRoutingCroppedJPEGURL(t *testing.T, rows int) string {
	t.Helper()
	im := image.NewGray(image.Rect(0, 0, 256, 74))
	for y := range 74 {
		for x := range 256 {
			im.SetGray(x, y, color.Gray{Y: uint8(128 + 100*math.Sin(float64(x)/9+float64(y)/14))})
		}
	}
	var buf bytes.Buffer
	if err := jpeg.Encode(&buf, im, &jpeg.Options{Quality: 10}); err != nil {
		t.Fatal(err)
	}
	decoded, err := jpeg.Decode(&buf)
	if err != nil {
		t.Fatal(err)
	}
	cropped := decoded.(interface {
		SubImage(image.Rectangle) image.Image
	}).SubImage(image.Rect(0, 0, 256, rows))
	buf.Reset()
	if err := png.Encode(&buf, cropped); err != nil {
		t.Fatal(err)
	}
	return "data:image/png;base64," + base64.StdEncoding.EncodeToString(buf.Bytes())
}

// imageRoutingJPEGURL encodes a square page as a JPEG of the given quality.
func imageRoutingJPEGURL(t *testing.T, side, quality int, pixel func(x, y int) uint8) string {
	t.Helper()
	im := image.NewGray(image.Rect(0, 0, side, side))
	for y := range side {
		for x := range side {
			im.SetGray(x, y, color.Gray{Y: pixel(x, y)})
		}
	}
	var buf bytes.Buffer
	if err := jpeg.Encode(&buf, im, &jpeg.Options{Quality: quality}); err != nil {
		t.Fatal(err)
	}
	return "data:image/jpeg;base64," + base64.StdEncoding.EncodeToString(buf.Bytes())
}

func imageRoutingImageURL(t *testing.T, w, h int, pixel func(x, y int) uint8) string {
	t.Helper()
	im := image.NewGray(image.Rect(0, 0, w, h))
	for y := range h {
		for x := range w {
			im.SetGray(x, y, color.Gray{Y: pixel(x, y)})
		}
	}
	var buf bytes.Buffer
	if err := png.Encode(&buf, im); err != nil {
		t.Fatal(err)
	}
	return "data:image/png;base64," + base64.StdEncoding.EncodeToString(buf.Bytes())
}
