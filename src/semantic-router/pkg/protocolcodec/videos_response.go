package protocolcodec

import (
	"bytes"
	"encoding/json"
	"maps"
	"reflect"
	"unicode/utf8"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

// VideoJobResponse is the validated, ephemeral provider-side metadata of an
// asynchronous video job. Only routing identity and status are interpreted;
// the remaining known wire fields retain their original JSON values so an ID
// rewrite cannot collapse omitted, null, empty, or numeric fields.
//
// This is not a public response or a persisted protocol envelope. Before any
// gateway exposes it, the integration must enforce routing authorization and
// egress policy for upstream references and provider metadata (e.g. file_name
// and profiler metadata). It does not represent synchronous video bytes,
// video deletion responses, or HTTP transport errors.
type VideoJobResponse struct {
	id     string
	status string
	fields map[string]json.RawMessage
}

// ID returns the raw provider ID, without inferring any Router prefix.
func (job VideoJobResponse) ID() string { return job.id }

// Status returns the asynchronous job lifecycle status.
func (job VideoJobResponse) Status() string { return job.status }

// The wire schema follows vLLM-Omni v0.34.0's async VideoResponse. The typed
// shape checks field names and types, but is never used to re-encode a reply:
// optional fields that decoded to the same Go value must stay distinct.
type videoJobResponseWire struct {
	ID                 string                     `json:"id"`
	Object             string                     `json:"object"`
	Status             string                     `json:"status"`
	Model              *string                    `json:"model"`
	Prompt             *string                    `json:"prompt"`
	Size               *string                    `json:"size"`
	Progress           *int64                     `json:"progress"`
	Seconds            *string                    `json:"seconds"`
	Quality            *string                    `json:"quality"`
	CreatedAt          *int64                     `json:"created_at"`
	CompletedAt        *int64                     `json:"completed_at"`
	ExpiresAt          *int64                     `json:"expires_at"`
	RemixedFromVideoID *string                    `json:"remixed_from_video_id"`
	Error              *videoJobErrorWire         `json:"error"`
	MediaType          *string                    `json:"media_type"`
	FileName           *string                    `json:"file_name"`
	InferenceTime      *float64                   `json:"inference_time_s"`
	FPS                *float64                   `json:"fps"`
	NumFrames          *int64                     `json:"num_frames"`
	Duration           *float64                   `json:"duration_s"`
	Metrics            map[string]json.RawMessage `json:"metrics"`
	StageDurations     map[string]float64         `json:"stage_durations"`
	PeakMemoryMB       *float64                   `json:"peak_memory_mb"`
	Action             *videoJobActionWire        `json:"action"`
}

type videoJobErrorWire struct {
	Code    json.RawMessage `json:"code"`
	Message *string         `json:"message"`
}

type videoJobActionWire struct {
	Data         []json.RawMessage `json:"data"`
	Shape        []int64           `json:"shape"`
	Dtype        *string           `json:"dtype"`
	RawActionDim *int64            `json:"raw_action_dim"`
	ActionMode   *string           `json:"action_mode"`
	DomainID     *int64            `json:"domain_id"`
}

// DecodeVideoJobResponse validates a bounded provider job object. Both the
// documented short create receipt and the full create/status object are
// accepted. Unknown fields fail closed rather than being silently discarded.
func DecodeVideoJobResponse(body []byte, limits llmprotocol.Limits) (VideoJobResponse, error) {
	policy := llmprotocol.Policy{Limits: limits}
	if err := validateProviderJSONDocument(body, policy, true, reflect.TypeOf(videoJobResponseWire{})); err != nil {
		return VideoJobResponse{}, err
	}
	var wire videoJobResponseWire
	if err := json.Unmarshal(body, &wire); err != nil {
		return VideoJobResponse{}, invalidVideoJobResponse(err)
	}
	if !validVideoJobID(wire.ID, limits) || !validVideoJobStatus(wire.Status) ||
		(wire.Error != nil && !validVideoJobError(wire.Error)) {
		return VideoJobResponse{}, invalidVideoJobResponse(nil)
	}
	var fields map[string]json.RawMessage
	if err := json.Unmarshal(body, &fields); err != nil {
		return VideoJobResponse{}, invalidVideoJobResponse(err)
	}
	if _, present := fields["object"]; present && wire.Object != "video" {
		return VideoJobResponse{}, invalidVideoJobResponse(nil)
	}
	return VideoJobResponse{id: wire.ID, status: wire.Status, fields: fields}, nil
}

func validVideoJobID(id string, limits llmprotocol.Limits) bool {
	return id != "" && utf8.ValidString(id) && len(id) <= limits.IdentifierBytes
}

func validVideoJobStatus(status string) bool {
	switch status {
	case "queued", "in_progress", "completed", "failed":
		return true
	default:
		return false
	}
}

func validVideoJobError(wire *videoJobErrorWire) bool {
	// vLLM-Omni accepts an int or string code, not a generic JSON value.
	// Never normalize an integral provider code into a string.
	code := bytes.TrimSpace(wire.Code)
	if wire.Message == nil || len(code) == 0 || bytes.Equal(code, []byte("null")) {
		return false
	}
	if code[0] == '"' {
		var value string
		return json.Unmarshal(code, &value) == nil
	}
	var value int64
	return json.Unmarshal(code, &value) == nil
}

func invalidVideoJobResponse(cause error) error {
	return llmprotocol.NewError(llmprotocol.ErrorUpstreamUnavailable, "invalid_video_job_response", "upstream video job metadata is invalid", cause)
}

// EncodeVideoJobResponse re-encodes the known provider metadata with the
// explicitly supplied ID. It neither chooses a route nor changes any other
// member (including remixed_from_video_id or nested error.code). The original
// object is unchanged, so it can be rendered again with a different ID.
//
// This is a provider-shape codec, not a public egress sanitization boundary.
// The gateway must apply authorization and upstream-reference filtering before
// exposing the result.
func EncodeVideoJobResponse(job VideoJobResponse, replacementID string, limits llmprotocol.Limits) ([]byte, error) {
	if len(job.fields) == 0 || !validVideoJobID(replacementID, limits) {
		return nil, invalidVideoJobResponse(nil)
	}
	fields := maps.Clone(job.fields)
	id, err := marshalWire(replacementID)
	if err != nil {
		return nil, err
	}
	fields["id"] = id
	body, err := marshalWire(fields)
	if err != nil {
		return nil, err
	}
	if err := validateProviderJSONDocument(body, llmprotocol.Policy{Limits: limits}, true, nil); err != nil {
		return nil, err
	}
	return body, nil
}
