package classification

import (
	"strings"
	"testing"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

func TestToolProgressBoundedReadChains(t *testing.T) {
	for _, cmd := range []string{
		"cd /repo && cat data.txt | grep -i value; ls -la src",
		"/env/bin/pip3 list 2>/dev/null | grep -i package; ls vendor/",
		"grep -n 'build' file.txt 2>&1|head -n 4|tail -2",
		"sed -n '3,8p' file && cat -n docs/index.md",
	} {
		var req llmprotocol.Request
		progressRun(&req, "one", cmd, "same")
		if got := progressRun(&req, "two", cmd, "same").Progress(); got.RepeatedReadResults != 2 {
			t.Errorf("missed repeated observation %q: %+v", cmd, got)
		}
		if got := progressRun(&req, "three", cmd, "different").Progress(); got.RepeatedReadResults != 1 {
			t.Errorf("changed output did not reset %q: %+v", cmd, got)
		}
	}
	for _, cmd := range []string{
		"ls | tee log", "ls && git clean", "cat file > out", "ls; sleep 1; ls",
		"cat a | tail -f", "tail -F output", "ls | tail --follow", "ls | tail -n1f",
		"cat $(touch x)", "grep -n word file;echo x", "ls || cat a", "cat file &",
		"cat a | grep -i x 2>other", "cat a | rg --pre cmd word", "cat file\nls",
		"pip install sample", "/bin/not-pip list", "ls; sed -i 1d file", "ls |",
		"cat a | grep 'x; touch file'", "ls | bash", "ls | grep -i $(id)",
		strings.Repeat("ls;", 20) + "ls",
	} {
		if boundedReadSequence(cmd) {
			t.Errorf("unsafe or unsupported chain counted as a read: %q", cmd)
		}
	}
}

func TestToolProgressCompoundReadKeepsActionIdentity(t *testing.T) {
	var req llmprotocol.Request
	for i, args := range []string{
		`{"command":"ls src | head -2","workdir":"/a"}`,
		`{"command":"ls lib | head -2","workdir":"/a"}`,
		`{"command":"ls lib | head -2","workdir":"/b"}`,
		`{"command":"ls lib | head -2","workdir":"/b","run_in_background":true}`,
	} {
		id := string(rune('a' + i))
		req.Messages = append(req.Messages, evidenceCall(id, "bash", args), evidenceResult(id, "same"))
		if got := RequestToolEvidence(&req)().Progress(); got.RepeatedReadResults != []int{1, 1, 1, 0}[i] {
			t.Fatalf("step %d: %+v", i, got)
		}
	}
}
