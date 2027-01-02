package protocolcodec

import (
	"encoding/json"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

// The minimal create receipt follows the vLLM-Omni v0.34.0 serving docs.
// The full job object follows protocol/videos.py in the same release. The
// fixtures are synthetic, and no claim of serving the Videos API is made.
func TestVideoJobResponseIDOnlyReencode(t *testing.T) {
	limits := llmprotocol.DefaultPolicy().Limits
	tests := []struct {
		name string
		body string
	}{
		{"minimal_create", `{"id":"job","status":"queued","created_at":1701234567}`},
		{"failed_retrieve", `{
			"id":"job","object":"video","status":"failed","model":"Wan-AI/Wan2.2-T2V",
			"prompt":"a cat","remixed_from_video_id":"","error":{"code":"moderation_blocked","message":"blocked"},
			"size":"1280x720","progress":0,"seconds":"4","quality":"default",
			"created_at":1701234567,"completed_at":1701234568,"expires_at":null,
			"media_type":"video/mp4","file_name":null,"inference_time_s":null,
			"fps":null,"num_frames":null,"duration_s":null,"metrics":null,"action":null,
			"stage_durations":{},"peak_memory_mb":0.0
		}`},
		{"completed", `{
			"id":"route:raw:job","object":"video","status":"completed","model":"provider",
			"prompt":"","remixed_from_video_id":null,"error":null,"size":null,"progress":100,
			"seconds":"4","quality":"high","created_at":1701234567,"completed_at":1701234577,
			"media_type":"video/mp4","expires_at":1701235000,"file_name":"video.mp4",
			"inference_time_s":10.5,"fps":24,"num_frames":96,"duration_s":4.0,
			"metrics":{"stages":{"steps":2,"samples":[0.1,0.2]}},
			"stage_durations":{"diffusion":10.2},"peak_memory_mb":123.4,
			"action":{"data":[[0.5]],"shape":[1,1],"dtype":"float32","raw_action_dim":1,"action_mode":null,"domain_id":0}
		}`},
		{"integer_error_code", `{"id":"job","status":"failed","error":{"code":9007199254740993,"message":"failed"}}`},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			job, err := DecodeVideoJobResponse([]byte(tt.body), limits)
			require.NoError(t, err)

			var expected map[string]json.RawMessage
			require.NoError(t, json.Unmarshal([]byte(tt.body), &expected))
			var id, status string
			require.NoError(t, json.Unmarshal(expected["id"], &id))
			require.NoError(t, json.Unmarshal(expected["status"], &status))
			require.Equal(t, id, job.ID())
			require.Equal(t, status, job.Status())

			encoded, err := EncodeVideoJobResponse(job, "origin:"+id, limits)
			require.NoError(t, err)
			expected["id"], err = json.Marshal("origin:" + id)
			require.NoError(t, err)
			var actual map[string]json.RawMessage
			require.NoError(t, json.Unmarshal(encoded, &actual))
			require.Len(t, actual, len(expected))
			for field, raw := range expected {
				require.Contains(t, actual, field)
				// Compacting removes insignificant whitespace but does not
				// normalize numbers, insert defaults, or change null to absent.
				var wantCompact, gotCompact []byte
				wantCompact, err = json.Marshal(raw)
				require.NoError(t, err)
				gotCompact, err = json.Marshal(actual[field])
				require.NoError(t, err)
				require.Equal(t, string(wantCompact), string(gotCompact), field)
			}

			// Repeated encodes are independent, and don't infer any existing
			// route prefix from the opaque provider ID.
			second, err := EncodeVideoJobResponse(job, "other:"+id, limits)
			require.NoError(t, err)
			again, err := DecodeVideoJobResponse(second, limits)
			require.NoError(t, err)
			require.Equal(t, "other:"+id, again.ID())
			require.Equal(t, id, job.ID())
		})
	}
}

func TestVideoJobResponseRejectsMalformedMetadata(t *testing.T) {
	limits := llmprotocol.DefaultPolicy().Limits
	for _, body := range []string{
		`null`,
		`{"status":"queued"}`,
		`{"id":"","status":"queued"}`,
		`{"id":3,"status":"queued"}`,
		`{"id":"job"}`,
		`{"id":"job","status":"unknown"}`,
		`{"id":"job","status":"queued","object":"video.deleted"}`,
		`{"id":"job","status":"queued","model":12}`,
		`{"id":"job","status":"queued","prompt":{}}`,
		`{"id":"job","status":"failed","error":{"message":"missing code"}}`,
		`{"id":"job","status":"failed","error":{"code":null,"message":"null code"}}`,
		`{"id":"job","status":"failed","error":{"code":"x","message":null}}`,
		`{"id":"job","status":"failed","error":{"code":1.2,"message":"x"}}`,
		`{"id":"job","status":"failed","error":{"code":"x","message":"x","extra":0}}`,
		`{"id":"job","status":"queued","unexpected":"value"}`,
		`{"id":"job","status":"queued","Status":"queued"}`,
		`{"id":"job","id":"other","status":"queued"}`,
		`{"id":"job","status":"queued","metrics":{"duplicate":1,"duplicate":2}}`,
		`{"id":"job","status":"queued"} {}`,
		`{"id":"\uD800","status":"queued"}`,
	} {
		_, err := DecodeVideoJobResponse([]byte(body), limits)
		require.Error(t, err, body)
		var protocolErr *llmprotocol.ProtocolError
		require.ErrorAs(t, err, &protocolErr, body)
		require.Equal(t, llmprotocol.ErrorUpstreamUnavailable, protocolErr.Category, body)
	}
}

func TestVideoJobResponseBounds(t *testing.T) {
	body := []byte(`{"id":"job","status":"queued","metrics":{"nested":[0]}}`)
	limits := llmprotocol.DefaultPolicy().Limits
	small := limits
	small.BodyBytes = len(body) - 1
	_, err := DecodeVideoJobResponse(body, small)
	require.Error(t, err)

	small = limits
	small.JSONDepth = 1
	_, err = DecodeVideoJobResponse(body, small)
	require.Error(t, err)

	small = limits
	small.IdentifierBytes = 2
	_, err = DecodeVideoJobResponse(body, small)
	require.Error(t, err)

	job, err := DecodeVideoJobResponse(body, limits)
	require.NoError(t, err)
	_, err = EncodeVideoJobResponse(job, "", limits)
	require.Error(t, err)
	_, err = EncodeVideoJobResponse(job, "longer", small)
	require.Error(t, err)
	_, err = EncodeVideoJobResponse(VideoJobResponse{}, "job", limits)
	require.Error(t, err)
	small = limits
	small.BodyBytes = len(body)
	_, err = EncodeVideoJobResponse(job, "route:job", small)
	require.Error(t, err)
}
