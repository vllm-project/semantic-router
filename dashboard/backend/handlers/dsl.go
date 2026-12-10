package handlers

import (
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/dsl/editor"
)

// maxDSLSourceBytes bounds the source of one editor request, such as an
// imported configuration. The active configuration never travels from the
// browser: ActiveDSLHandler decompiles it on the server.
const maxDSLSourceBytes = 8 << 20

// MaxDSLRequestBytes bounds an editor request body: its source, JSON-escaped.
const MaxDSLRequestBytes = 2*maxDSLSourceBytes + 4<<10

// Bound concurrent editor work without leaving timed-out compilation goroutines
// running in the background. Editor operations only transform supplied text.
var dslEditorSlots = make(chan struct{}, 4)

// writeDSLSourceTooLarge answers a source past the editor's limit with a
// message the editor shows as is.
func writeDSLSourceTooLarge(w http.ResponseWriter, size int) {
	message := fmt.Sprintf("The source is larger than the editor's %d MB limit.", maxDSLSourceBytes>>20)
	if size > 0 {
		message = fmt.Sprintf("The source is %.1f MB, larger than the editor's %d MB limit.", float64(size)/(1<<20), maxDSLSourceBytes>>20)
	}
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(http.StatusRequestEntityTooLarge)
	_ = json.NewEncoder(w).Encode(map[string]any{
		"error":       "source_too_large",
		"bytes":       size,
		"limit_bytes": maxDSLSourceBytes,
		"message":     message,
	})
}

func DSLEditorHandler(operation string) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodPost {
			w.WriteHeader(http.StatusMethodNotAllowed)
			return
		}
		var input struct {
			Source *string `json:"source"`
		}
		decoder := json.NewDecoder(http.MaxBytesReader(w, r.Body, MaxDSLRequestBytes))
		decoder.DisallowUnknownFields()
		if err := decoder.Decode(&input); err != nil || input.Source == nil {
			var tooLarge *http.MaxBytesError
			if errors.As(err, &tooLarge) {
				writeDSLSourceTooLarge(w, 0)
				return
			}
			http.Error(w, "Expected bounded JSON source", http.StatusBadRequest)
			return
		}
		if len(*input.Source) > maxDSLSourceBytes {
			writeDSLSourceTooLarge(w, len(*input.Source))
			return
		}
		if err := decoder.Decode(new(any)); err != io.EOF {
			http.Error(w, "Expected one JSON document", http.StatusBadRequest)
			return
		}
		select {
		case dslEditorSlots <- struct{}{}:
			defer func() { <-dslEditorSlots }()
		default:
			w.Header().Set("Retry-After", "1")
			http.Error(w, "Editor is busy; retry shortly", http.StatusServiceUnavailable)
			return
		}
		if r.Context().Err() != nil {
			return
		}
		var result any
		switch operation {
		case "compile":
			result = editor.Compile(*input.Source)
		case "validate":
			result = editor.Validate(*input.Source)
		case "parse":
			result = editor.Parse(*input.Source)
		case "decompile":
			result = editor.Decompile(*input.Source)
		case "format":
			result = editor.Format(*input.Source)
		default:
			http.NotFound(w, r)
			return
		}
		w.Header().Set("Content-Type", "application/json")
		w.Header().Set("Cache-Control", "no-store")
		_ = json.NewEncoder(w).Encode(result)
	}
}
