// Replay recorded Chat Completions prefixes through the Router's actual
// tool-evidence extractor. No model, backend, or task command is executed.
package main

import (
	"bufio"
	"encoding/json"
	"flag"
	"fmt"
	"os"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/classification"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/protocolcodec"
)

func main() {
	shadow := flag.Bool("shadow", false, "emit only the latest eligible local observation for offline review")
	flag.Parse()
	scanner := bufio.NewScanner(os.Stdin)
	scanner.Buffer(make([]byte, 64*1024), 32*1024*1024)
	encoder := json.NewEncoder(os.Stdout)
	policy := llmprotocol.DefaultPolicy()
	policy.SourcePreservation = llmprotocol.SourceDisabled
	for scanner.Scan() {
		var row struct {
			Step    int             `json:"step"`
			Request json.RawMessage `json:"request"`
		}
		if err := json.Unmarshal(scanner.Bytes(), &row); err != nil {
			fail(err)
		}
		request, _, _, err := (protocolcodec.OpenAIChatCodec{}).DecodeRequest(row.Request, policy)
		if err != nil {
			fail(fmt.Errorf("step %d: %w", row.Step, err))
		}
		evidence := classification.RequestToolEvidence(&request)()
		if *shadow {
			review := ""
			if classification.InvalidRecentToolCalls(&request) == 0 {
				review = evidence.AmbiguousToolResult()
			}
			if err := encoder.Encode(struct {
				Step   int    `json:"step"`
				Review string `json:"review"`
			}{row.Step, review}); err != nil {
				fail(err)
			}
			continue
		}
		if err := encoder.Encode(struct {
			Step     int                          `json:"step"`
			Evidence *classification.ToolEvidence `json:"evidence"`
		}{row.Step, evidence}); err != nil {
			fail(err)
		}
	}
	if err := scanner.Err(); err != nil {
		fail(err)
	}
}

func fail(err error) { fmt.Fprintln(os.Stderr, err); os.Exit(1) }
