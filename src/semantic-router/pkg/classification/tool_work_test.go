package classification

import (
	"encoding/json"
	"testing"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

func TestToolWorkOfAShellCommand(t *testing.T) {
	looks, makes, runs := ToolWork{}, ToolWork{Makes: true}, ToolWork{Runs: true}
	both, before := ToolWork{Makes: true, Runs: true, RunsMade: true}, ToolWork{Makes: true, Runs: true}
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
		"git add -A && git commit -m 'fix'":                          looks,
		"mkdir -p out && cp a out/":                                  looks,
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
		"cat > t.py <<'EOF'\nprint(1)\nEOF\npython3 t.py":            runs,
		"sed -i 's/a/b/' x.go && go build ./...":                     both,
		"python gen.py > data.json":                                  runs,
		"python gen.py > data.json && python check.py data.json":     runs,
		"(cd web && npm run build) > build.log 2>&1; tail build.log": runs,
		"for f in *.c; do gcc -c $f; done":                           runs,
		"echo 'unterminated":                                         looks,
		"cat > x <<EOF\nnever closed\npython a.py":                   makes,
		"git stash && cargo test; git stash pop":                     runs,
		"awk '{print $1 > \"/dev/stderr\"}' f":                       looks,
		"docker compose up -d":                                       runs,
		"python -c \"import json; json.dump({}, open('a.json', 'w'))\" && ls -la": makes,

		// Setting the work up, or tidying it, is not the work.
		"git checkout -b feat/x && cat src/index.ts":   looks,
		"mkdir -p src/new && touch src/new/a.ts":       looks,
		"cp a.ts b.ts && mv b.ts c.ts && rm c.ts":      looks,
		"tar xzf a.tgz && chmod +x a/run.sh":           looks,
		"git checkout -b feat/x && npm test":           runs,
		"git diff > fix.patch":                         looks,
		"npm install left-pad > /tmp/install.txt":      looks,
		"cat entity/entity-methods-patch.ts | head -5": looks,

		// Wrapper options belong to the wrapper, not the command it runs.
		"nice -n 10 ls":                                       looks,
		"nice -n10 ls":                                        looks,
		"nice --adjustment 10 cat a.go":                       looks,
		"nice --adjustment=10 make":                           runs,
		"sudo -u dev ls":                                      looks,
		"sudo --user dev -g staff git diff":                   looks,
		"sudo -n make":                                        runs,
		"sudo -udev go test ./...":                            runs,
		"sudo --user=dev -- sed -i 's/a/b/' a.go":             makes,
		"sudo -n -u dev nice -n 10 sed -i 's/a/b/' a.go":      makes,
		"sudo -u dev git apply --check fix.patch":             looks,
		"sudo -u dev timeout -s TERM -k 5s 30s nice -n 10 ls": looks,
		"timeout --signal TERM 10s sudo -u dev go test ./...": runs,
		"nice -n 10 sed -i 's/a/b/' a.go && sudo -u dev make": both,
		"/usr/bin/nice -n 5 ls":                               looks,
		"env -u LANG FOO=1 sudo -u dev cat a.go":              looks,
		"stdbuf -o L grep x a.go":                             looks,
		"time -f '%e' ls":                                     looks,
		"find src | xargs -n 2 cat":                           looks,
		"timeout -s TERM 30s nice -n 10 git diff":             looks,
		"sudo -u ls make":                                     runs,
		"sudo -u dev -- ls":                                   looks,
		"sudo -u":                                             looks,

		// An edit in place or a patch is.
		"cd /app && sed -n 1,9p a.ts && sed -Ei 's/a/b/' a.ts":        makes,
		"sed --in-place=.bak 's/a/b/' a.ts":                           makes,
		"perl -0pi -e 's/a/b/' a.ts":                                  makes,
		"grep -rl a src | xargs sed -i 's/a/b/'":                      makes,
		"timeout 20 patch -p1 < fix.diff":                             makes,
		"git apply fix.patch":                                         makes,
		"git apply --check fix.patch":                                 looks,
		"timeout 20 patch -p1 --dry-run <fix.patch":                   looks,
		"patch --dry-run<fix.patch":                                   looks,
		"git apply --check<fix.patch":                                 looks,
		"git apply --stat fix.patch":                                  looks,
		"git apply --numstat --summary fix.patch":                     looks,
		"git apply --check --apply fix.patch":                         makes,
		"git apply -- --check":                                        makes,
		"patch -- --dry-run":                                          makes,
		"patch --dry-run <fix.patch && go test ./...":                 runs,
		"git apply --check fix.patch && git apply fix.patch":          makes,
		"go vet ./... && sed -i 's/a/b/' x.go":                        before,
		"git am < 0001.patch && make":                                 both,
		"perl -ne 'print if /i/' a.ts":                                runs,
		"for f in src/*.ts; do sed -i 's/a/b/' $f; done":              makes,
		"sed -i 's/a/b/' /tmp/a.ts && sed -i 's/a/b/' $TMPDIR/a.ts":   looks,
		"git apply <<'P'\n--- /dev/null\n+++ b/tests/tmp/a.ts\n@@\nP": looks,

		// What a program prints is its output, wherever it goes.
		"npm test > run.log 2>&1":                       runs,
		"npx jest > /tmp/out.txt":                       runs,
		"npx jest --json > results.json":                runs,
		"npm test || echo '- a fails' >> TODO.md":       before,
		"npm test 2>&1 | tee out.txt | tail -5":         runs,
		"npm test 2>&1 | grep -v ok | tee failures.txt": runs,
		"(cd web && npm run build) > build.txt 2>&1":    runs,
		"node -e 'a => b' 2> /dev/null":                 runs,

		// A test, a scratch file or a log is not the work.
		"cat > /tmp/probe.js <<'EOF'\nx\nEOF":           looks,
		"cat > $TMPDIR/a.py <<'EOF'\nx\nEOF":            looks,
		"cat > \"${S}/a.mjs\" <<'EOF'\nx\nEOF":          looks,
		"cat a.ts > /dev/null; echo done > /dev/stderr": looks,
		"grep -c FAIL a.txt > fails.out":                looks,
		"echo started >> run.log":                       looks,
		"mkdir -p tests/tmp && cat > tests/tmp/probe.test.ts <<'EOF'\nimport { a } from '../../src/a'\nEOF\nnpx vitest run tests/tmp": runs,
		"cat > src/a.test.ts <<'EOF'\nx\nEOF\nnpx vitest run":                                                                         runs,
		"cat > pkg/a/a_test.go <<'EOF'\nx\nEOF\ngo test ./pkg/a":                                                                      runs,
		"cat > src/__tests__/a.ts <<'EOF'\nx\nEOF":                                                                                    looks,
		"cat > test_a.py <<'EOF'\nx\nEOF\npytest -q":                                                                                  runs,
		"cat > app/src/FooTest.java <<'EOF'\nx\nEOF\nmvn -q test":                                                                     runs,
		"cat > scratch2.mjs <<'EOF'\nx\nEOF\nnode scratch2.mjs && rm scratch2.mjs":                                                    runs,
		"cat > src/latest.ts <<'EOF'\nx\nEOF":                                                                                         makes,
		"cat > src/templates/contest.py <<'EOF'\nx\nEOF":                                                                              makes,

		// Nor is a script that the command which writes it runs.
		"cat > a.mjs <<'EOF'\nx\nEOF\nnode a.mjs; rm a.mjs":                       runs,
		"cat > /app/a.mjs <<'EOF'\nx\nEOF\ncd /app && node a.mjs > a.txt":         runs,
		"cat > a.mjs <<'EOF'\nx\nEOF\nnpx tsc && node a.mjs":                      runs,
		"cat > run.sh <<'EOF'\nmake\nEOF\nchmod +x run.sh && ./run.sh":            runs,
		"cat > src/a.ts <<'EOF'\nx\nEOF\ncat > a.mjs <<'EOF'\ny\nEOF\nnode a.mjs": both,
		"cat > src/a.ts <<'EOF'\nx\nEOF\nnpx tsc --noEmit && npx vitest run":      both,

		// A script on the command line that writes a file edits it, and checks nothing.
		"python3 - <<'EOF'\np = 'src/a.ts'\ns = open(p).read()\ns = s.replace('a', 'b')\nopen(p, 'w').write(s)\nEOF":     makes,
		"python3 - <<'EOF'\ns = open('src/a.ts').read(); open('src/a.ts', \"w\").write(s)\nEOF\nnpx vitest run":          both,
		"cd /app && python3 - <<'EOF'\nopen('src/a.ts', 'a').write(s)\nEOF":                                              makes,
		"python3 <<'EOF'\nimport os\nwith open(os.path.join(root, 'a.ts'), mode='a') as f:\n    f.write('x')\nEOF":       looks,
		"python3 - <<'EOF'\nfrom pathlib import Path\np = Path('src/a.ts')\np.write_text(p.read_text())\nEOF":            makes,
		"python3 - <<'EOF'\np = 'src/a.ts'\nopen(p, 'w').write(a)\np = 'src/a.test.ts'\nopen(p, 'w').write(b)\nEOF":      makes,
		"python3 - <<'EOF'\nd = tempfile.mkdtemp()\nopen(os.path.join(d, 'a.txt'), 'w').write('x')\nprint(load(d))\nEOF": looks,
		"python3 - <<'EOF'\nfor p in files:\n    open(p, 'w').write('x')\nEOF":                                           looks,
		"node -e \"const fs = require('fs'); fs.writeFileSync('src/a.ts', 'x')\"":                                        makes,
		"python3 - <<'EOF'\nprint(open('src/a.ts', 'r', encoding='utf-8').read())\nEOF":                                  runs,
		"python3 - <<'EOF'\nimport json\njson.dump(d, open('/tmp/d.json', 'w'))\nEOF":                                    looks,
		"python3 - <<'EOF'\nout = '/tmp/d.json'\nwith open(out, 'w') as f:\n    f.write('x')\nEOF":                       looks,
		"python3 - <<'EOF'\nopen('tests/tmp/probe.test.ts', 'w').write('x')\nEOF\nnpx vitest run tests/tmp":              runs,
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
		{"Edit", `{"file_path":"/app/src/a.ts"}`, ToolWork{Makes: true}},
		{"Write", `{"file_path":"a","content":"b"}`, ToolWork{Makes: true}},
		{"Edit", `{}`, ToolWork{Makes: true}},
		{"Write", `{"file_path":"/tmp/a.ts","content":"b"}`, ToolWork{}},
		{"Write", `{"file_path":"/root/.claude/plans/a.md","content":"b"}`, ToolWork{}},
		{"write_to_file", `{"TargetFile":"/root/.gemini/antigravity-cli/brain/1/task.md"}`, ToolWork{}},
		{"Write", `{"file_path":"C:\\dev\\test-app\\src\\a.ts","content":"b"}`, ToolWork{Makes: true}},
		{"Write", `{"file_path":"C:\\dev\\app\\tests\\a.ts","content":"b"}`, ToolWork{}},
		{"write", `{"filePath":"/app/src/a.test.ts","content":"b"}`, ToolWork{}},
		{"write_to_file", `{"TargetFile":"/app/scratch/a.ts"}`, ToolWork{}},
		{"str_replace_editor", `{"command":"str_replace","path":"/app/a.py"}`, ToolWork{Makes: true}},
		{"str_replace_editor", `{"command":"view","path":"/app/a.py"}`, ToolWork{}},
		{"apply_patch", "*** Begin Patch", ToolWork{Makes: true}},
		{"apply_patch", "*** Begin Patch\n*** Update File: src/a.ts\n@@\n*** Add File: tests/a.ts\n", ToolWork{Makes: true}},
		{"apply_patch", "*** Begin Patch\n*** Add File: tests/tmp/a.ts\n+x\n", ToolWork{}},
		{"apply_patch", `{"input":"*** Begin Patch\n*** Add File: tmp/a.ts\n+x"}`, ToolWork{}},
		{"Read", `{"file_path":"a"}`, ToolWork{}},
		{"shell", `{"command":["bash","-lc","go vet ./... && go test ./..."]}`, ToolWork{Runs: true}},
		{"shell", `{"command":["rg","x"]}`, ToolWork{}},
		{"exec_command", `{"cmd":"apply_patch <<'EOF'\n*** Begin Patch\nEOF"}`, ToolWork{Makes: true}},
		{"exec_command", `{"cmd":"apply_patch <<'EOF'\n*** Begin Patch\n*** Add File: /tmp/a.py\nEOF\npython /tmp/a.py"}`, ToolWork{Runs: true}},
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
