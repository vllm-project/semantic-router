package classification

import (
	"encoding/json"
	"testing"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

func TestToolWorkOfAShellCommand(t *testing.T) {
	looks, makes, runs := ToolWork{}, ToolWork{Makes: true}, ToolWork{Runs: true}
	both := ToolWork{Makes: true, Runs: true, RunsMade: true}
	for command, want := range map[string]ToolWork{
		"ls -la && cat main.go | head -50":                           looks,
		"cd /app && git status && git diff HEAD~1":                   looks,
		"grep -rn 'func main' . 2>/dev/null | wc -l":                 looks,
		"sed -n '1,80p' server.py":                                   looks,
		"find . -name '*.go' -newer go.mod 2>&1":                     looks,
		"echo \"a > b; python x\"":                                   looks,
		"# python run.py\nls":                                        looks,
		"pip install -q numpy && npm ci":                             looks,
		"go mod download":                                            looks,
		"curl -s http://localhost:8080/health":                       looks,
		"":                                                           looks,
		"cat > a.py <<'EOF'\npython x\nmake\nEOF":                    makes,
		"cat <<EOF > conf.yaml\na: 1\nEOF\nls":                       makes,
		"echo ok >> notes.txt":                                       makes,
		"sed -i 's/a/b/' main.go":                                    makes,
		"git add -A && git commit -m 'fix'":                          makes,
		"mkdir -p out && cp a out/":                                  makes,
		"printf 'x' | tee result":                                    makes,
		"pytest -q 2>&1 | tail -20":                                  runs,
		"go test ./... 2>/tmp/err":                                   runs,
		"cd build && make -j8 && ctest":                              runs,
		"FOO=1 timeout 60 python3 -m unittest":                       runs,
		"sudo -E ./server --port 80 &":                               runs,
		"npm test -- --run":                                          runs,
		"cargo build --release":                                      runs,
		"bash -lc 'cd /app && pytest'":                               runs,
		"bash -c \"grep x y\"":                                       looks,
		"bash run.sh":                                                runs,
		"if [ -f x ]; then python x; fi":                             runs,
		"python - <<'P'\nprint(open('a').read())\nP":                 runs,
		"cat > t.py <<'EOF'\nprint(1)\nEOF\npython3 t.py":            both,
		"sed -i 's/a/b/' x.go && go build ./...":                     both,
		"python gen.py > data.json":                                  {Makes: true, Runs: true},
		"python gen.py > data.json && python check.py data.json":     both,
		"(cd web && npm run build) > build.log 2>&1; tail build.log": {Makes: true, Runs: true},
		"for f in *.c; do gcc -c $f; done":                           runs,
		"echo 'unterminated":                                         looks,
		"cat > x <<EOF\nnever closed\npython a.py":                   makes,
		"git stash && cargo test; git stash pop":                     both,
		"awk '{print $1 > \"/dev/stderr\"}' f":                       looks,
		"docker compose up -d":                                       runs,
		"python -c \"import json; json.dump({}, open('a.json', 'w'))\" && ls -la": runs,
	} {
		arguments, _ := json.Marshal(map[string]any{"command": command, "description": "x"})
		if got := ToolWorkOf(&llmprotocol.ToolCall{Name: "Bash", Arguments: string(arguments)}); got != want {
			t.Errorf("%q: %+v, want %+v", command, got, want)
		}
	}
}

func TestToolWorkOfEachHarnesssTools(t *testing.T) {
	for _, tt := range []struct {
		name, arguments string
		want            ToolWork
	}{
		{"Edit", `{"file_path":"a"}`, ToolWork{Makes: true}},
		{"Write", `{"file_path":"a","content":"b"}`, ToolWork{Makes: true}},
		{"apply_patch", "*** Begin Patch", ToolWork{Makes: true}},
		{"Read", `{"file_path":"a"}`, ToolWork{}},
		{"shell", `{"command":["bash","-lc","go vet ./... && go test ./..."]}`, ToolWork{Runs: true}},
		{"shell", `{"command":["rg","x"]}`, ToolWork{}},
		{"exec_command", `{"cmd":"apply_patch <<'EOF'\n*** Begin Patch\nEOF"}`, ToolWork{Makes: true}},
		{"run_command", `{"CommandLine":"make test"}`, ToolWork{Runs: true}},
		{"bash", `not json`, ToolWork{}},
		{"mcp__jira__search", `{"command":"make"}`, ToolWork{}},
	} {
		if got := ToolWorkOf(&llmprotocol.ToolCall{Name: tt.name, Arguments: tt.arguments}); got != tt.want {
			t.Errorf("%s %s: %+v, want %+v", tt.name, tt.arguments, got, tt.want)
		}
	}
	if got := ToolWorkOf(nil); got != (ToolWork{}) {
		t.Errorf("no call works: %+v", got)
	}
}
