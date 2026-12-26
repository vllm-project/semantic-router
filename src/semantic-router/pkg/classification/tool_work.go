package classification

import (
	"encoding/json"
	"path"
	"slices"
	"strings"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

// ToolWork is what an agent's tool call does to its task: it makes something,
// an edit or a command that leaves files changed, or it runs something, such as
// a program, a build or a test. A call that only looks, or installs a package,
// does neither.
type ToolWork struct {
	Makes bool
	Runs  bool
	// RunsMade is a single command that makes something and then runs
	// something, as in "cat > check.py <<EOF ... EOF; python check.py".
	RunsMade bool
}

// The tools agent harnesses edit files and run commands with, by their names in
// lower case: Claude Code, Codex, OpenCode, OpenClaw, Pi and Antigravity.
var (
	editTools = toolNames("write", "edit", "multiedit", "notebookedit", "patch", "apply_patch", "str_replace_editor", "str_replace_based_edit_tool",
		"create_file", "edit_file", "write_file", "write_to_file", "replace_file_content", "multi_replace_file_content")
	shellTools = toolNames("bash", "shell", "shell_command", "exec_command", "exec", "run_command", "run_shell_command", "execute_command", "terminal")
)

func toolNames(names ...string) map[string]bool {
	set := make(map[string]bool, len(names))
	for _, name := range names {
		set[name] = true
	}
	return set
}

// ToolWorkOf reads a tool call from its name and arguments alone.
func ToolWorkOf(call *llmprotocol.ToolCall) ToolWork {
	if call == nil {
		return ToolWork{}
	}
	switch name := strings.ToLower(call.Name); {
	case editTools[name]:
		return ToolWork{Makes: true}
	case shellTools[name]:
		return shellWork(shellCommand(call.Arguments))
	}
	return ToolWork{}
}

// shellCommand is the command line in a shell tool's arguments: a string, or
// the argument vector Codex sends, whose last element is the script of a
// "bash -lc".
func shellCommand(arguments string) string {
	var input map[string]json.RawMessage
	if json.Unmarshal([]byte(arguments), &input) != nil {
		return ""
	}
	for _, key := range []string{"command", "cmd", "script", "CommandLine"} {
		raw, ok := input[key]
		if !ok {
			continue
		}
		var line string
		if json.Unmarshal(raw, &line) == nil {
			return line
		}
		var vector []string
		if json.Unmarshal(raw, &vector) == nil && len(vector) > 0 {
			if len(vector) > 2 && shells[path.Base(vector[0])] {
				return vector[len(vector)-1]
			}
			return strings.Join(vector, " ")
		}
	}
	return ""
}

func shellWork(command string) ToolWork {
	var work ToolWork
	for _, step := range shellSteps(command, 0) {
		makes, runs := step.work()
		if runs {
			work.Runs = true
			work.RunsMade = work.RunsMade || work.Makes
		}
		work.Makes = work.Makes || makes
	}
	return work
}

var (
	shells = toolNames("bash", "sh", "zsh", "dash", "ksh")
	// wrappers run the command that follows them.
	wrappers = toolNames("sudo", "time", "nohup", "env", "timeout", "exec", "command", "nice", "stdbuf", "then", "do", "else", "elif", "if", "while", "until", "!", "xargs")
	// lookers only show something, or set the shell up.
	lookers = toolNames("ls", "ll", "cat", "bat", "head", "tail", "less", "more", "grep", "egrep", "fgrep", "rg", "ag", "find", "fd", "wc", "file", "stat", "pwd", "which",
		"type", "whereis", "echo", "printf", "tree", "du", "df", "printenv", "ps", "top", "free", "uname", "id", "whoami", "date", "hostname", "cd", "pushd", "popd",
		"sleep", "true", "false", "test", "[", "[[", "diff", "cmp", "sort", "uniq", "cut", "tr", "awk", "gawk", "jq", "yq", "column", "nl", "xxd", "od", "hexdump", "strings",
		"readlink", "realpath", "basename", "dirname", "md5sum", "sha1sum", "sha256sum", "history", "man", "help", "export", "set", "unset", "source", ".", "alias", "read",
		"wait", "kill", "pkill", "pgrep", "lsof", "netstat", "ss", "curl", "wget", "nproc", "lscpu", "for", "done", "fi", "esac", "case", "in", "return", "exit", "trap", "umask", "ulimit",
		"command_not_found", "objdump", "nm", "ldd", "readelf", "tmux", "clear", "tput", "seq", "rev", "fold", "paste", "comm", "sed")
	// makers change files without running what is in them.
	makers = toolNames("mv", "cp", "rm", "mkdir", "rmdir", "touch", "chmod", "chown", "ln", "tar", "unzip", "gunzip", "gzip", "zip", "tee", "patch", "apply_patch", "dd", "truncate", "rsync", "install")
	// installers bring packages, which is neither the work nor a check of it.
	installers = toolNames("pip", "pip3", "pipx", "apt", "apt-get", "apk", "yum", "dnf", "brew", "conda", "mamba", "gem", "corepack", "nvm", "rustup", "tlmgr", "dpkg")
	// managers install with some subcommands and run with the others.
	managers        = toolNames("npm", "yarn", "pnpm", "bun", "cargo", "go", "uv", "poetry", "bundle", "composer")
	installCommands = toolNames("install", "i", "ci", "add", "remove", "update", "upgrade", "get", "mod", "sync", "lock", "fetch", "download", "pip", "init", "create", "venv")
	gitLooks        = toolNames("log", "status", "diff", "show", "branch", "blame", "grep", "remote", "rev-parse", "ls-files", "ls-tree", "describe", "config", "reflog", "shortlog", "cat-file", "rev-list", "tag", "fetch", "help", "version")
)

// shellStep is one simple command of a command line.
type shellStep struct {
	words []string
	// writes is a redirect of its output into a file.
	writes bool
}

func (s shellStep) work() (makes, runs bool) {
	words := s.words
	for len(words) > 0 {
		word := words[0]
		switch {
		case wrappers[word]:
			words = words[1:]
			// timeout's limit, nice's level and the options of either.
			for len(words) > 0 && (strings.HasPrefix(words[0], "-") || word == "timeout" && isDuration(words[0])) {
				words = words[1:]
			}
			continue
		case isAssignment(word):
			words = words[1:]
			continue
		}
		break
	}
	if len(words) == 0 {
		return s.writes, false
	}
	program, rest := path.Base(words[0]), words[1:]
	sub := ""
	for _, word := range rest {
		if !strings.HasPrefix(word, "-") {
			sub = word
			break
		}
	}
	switch {
	case program == "git":
		return s.writes || !gitLooks[sub], false
	case program == "sed":
		return s.writes || slices.ContainsFunc(rest, func(word string) bool { return strings.HasPrefix(word, "-i") || word == "--in-place" }), false
	case lookers[program]:
		return s.writes, false
	case makers[program]:
		return true, false
	case installers[program], managers[program] && installCommands[sub]:
		return s.writes, false
	}
	return s.writes, true
}

func isAssignment(word string) bool {
	name, _, ok := strings.Cut(word, "=")
	return ok && name != "" && strings.IndexFunc(name, func(r rune) bool {
		return r != '_' && (r < 'a' || r > 'z') && (r < 'A' || r > 'Z') && (r < '0' || r > '9')
	}) < 0
}

func isDuration(word string) bool {
	return word != "" && word[0] >= '0' && word[0] <= '9'
}

// maxShellDepth bounds scripts inside scripts, as in bash -c "bash -c ...".
const maxShellDepth = 3

// shellSteps splits a command line into the simple commands it runs, in order.
// It reads quoting, here-documents and redirects, which is enough to tell the
// programs from their arguments and the text they write.
func shellSteps(command string, depth int) []shellStep {
	var (
		steps    []shellStep
		step     shellStep
		word     strings.Builder
		inWord   bool
		heredocs []string
	)
	endWord := func() {
		if inWord {
			step.words = append(step.words, word.String())
			word.Reset()
			inWord = false
		}
	}
	endStep := func() {
		endWord()
		if len(step.words) > 0 || step.writes {
			steps = append(steps, scriptSteps(step, depth)...)
		}
		step = shellStep{}
	}
	for i := 0; i < len(command); {
		c := command[i]
		switch {
		case c == '\\' && i+1 < len(command):
			if command[i+1] != '\n' {
				word.WriteByte(command[i+1])
				inWord = true
			}
			i += 2
		case c == '\'' || c == '"':
			text, next := quotedText(command, i)
			word.WriteString(text)
			inWord = true
			i = next
		case c == '#' && !inWord:
			i = lineEnd(command, i)
		case c == '\n':
			endStep()
			i++
			for _, tag := range heredocs {
				i = afterHeredoc(command, i, tag)
			}
			heredocs = nil
		case strings.HasPrefix(command[i:], "<<") && !strings.HasPrefix(command[i:], "<<<"):
			endWord()
			tag, next := heredocTag(command, i+2)
			heredocs = append(heredocs, tag)
			i = next
		case c == '>':
			stderr := inWord && word.String() == "2"
			if inWord && isDuration(word.String()) {
				word.Reset()
				inWord = false
			}
			target, next := redirectTarget(command, i)
			step.writes = step.writes || target != "" && !stderr && !strings.HasPrefix(target, "/dev/")
			i = next
		case c == ' ' || c == '\t' || c == '\r':
			endWord()
			i++
		case c == '&' && i+1 < len(command) && command[i+1] == '>':
			endWord()
			i++
		case strings.IndexByte(";|&()", c) >= 0, (c == '{' || c == '}') && !inWord:
			endStep()
			i++
		default:
			word.WriteByte(c)
			inWord = true
			i++
		}
	}
	endStep()
	return steps
}

// scriptSteps is a step, or the steps of the script a shell runs in it.
func scriptSteps(step shellStep, depth int) []shellStep {
	if depth >= maxShellDepth || len(step.words) < 3 || !shells[path.Base(step.words[0])] {
		return []shellStep{step}
	}
	for index, word := range step.words[1 : len(step.words)-1] {
		if strings.HasPrefix(word, "-") && strings.HasSuffix(word, "c") {
			return shellSteps(step.words[index+2], depth+1)
		}
	}
	return []shellStep{step}
}

// quotedText is the text of the quoted string that opens at i, and the index
// after it. An open string runs to the end.
func quotedText(command string, i int) (string, int) {
	quote := command[i]
	var text strings.Builder
	for i++; i < len(command) && command[i] != quote; i++ {
		if quote == '"' && command[i] == '\\' && i+1 < len(command) {
			i++
		}
		text.WriteByte(command[i])
	}
	return text.String(), min(i+1, len(command))
}

func lineEnd(command string, i int) int {
	if end := strings.IndexByte(command[i:], '\n'); end >= 0 {
		return i + end
	}
	return len(command)
}

// heredocTag is the word that ends a here-document, after its "<<".
func heredocTag(command string, i int) (string, int) {
	for i < len(command) && (command[i] == '-' || command[i] == ' ' || command[i] == '\t') {
		i++
	}
	if i < len(command) && (command[i] == '\'' || command[i] == '"') {
		return quotedText(command, i)
	}
	start := i
	for i < len(command) && strings.IndexByte(" \t\n;|&<>()", command[i]) < 0 {
		i++
	}
	return strings.TrimPrefix(command[start:i], "\\"), i
}

// afterHeredoc is the index after the line that ends a here-document whose
// text starts at i.
func afterHeredoc(command string, i int, tag string) int {
	for i < len(command) {
		end := lineEnd(command, i)
		line := strings.TrimSpace(command[i:end])
		i = min(end+1, len(command))
		if line == tag {
			break
		}
	}
	return i
}

// redirectTarget is the file a ">" or ">>" at i writes to, "" for another file
// descriptor, and the index after it.
func redirectTarget(command string, i int) (string, int) {
	for i < len(command) && (command[i] == '>' || command[i] == '|') {
		i++
	}
	if i < len(command) && command[i] == '&' {
		for i++; i < len(command) && (command[i] >= '0' && command[i] <= '9' || command[i] == '-'); i++ {
		}
		return "", i
	}
	for i < len(command) && (command[i] == ' ' || command[i] == '\t') {
		i++
	}
	if i < len(command) && (command[i] == '\'' || command[i] == '"') {
		return quotedText(command, i)
	}
	start := i
	for i < len(command) && strings.IndexByte(" \t\n;|&<>()", command[i]) < 0 {
		i++
	}
	return command[start:i], i
}
