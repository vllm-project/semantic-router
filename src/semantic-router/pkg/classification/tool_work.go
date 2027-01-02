package classification

import (
	"cmp"
	"encoding/json"
	"path"
	"regexp"
	"slices"
	"strings"
	"unicode"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

// ToolWork is what an agent's tool call does to its task: it edits the work, or
// it runs something, such as a program, a build or a test. A call that only
// looks does neither, and neither does one that makes a branch or a folder,
// copies or moves files, commits, or installs a package.
type ToolWork struct {
	// Makes is an edit of a file of the work (isWork).
	Makes bool
	Runs  bool
	// RunsMade is a single command that edits the work and then runs
	// something, as in "sed -i s/a/b/ a.go && go test ./...".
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
		return ToolWork{Makes: editsWork(call.Arguments)}
	case shellTools[name]:
		return shellWork(shellCommand(call.Arguments))
	}
	return ToolWork{}
}

// editsWork reports whether an edit tool's call edits a file of the work, which
// it does when its arguments name none.
func editsWork(arguments string) bool {
	var input map[string]any
	if json.Unmarshal([]byte(arguments), &input) != nil {
		return patchesWork(arguments)
	}
	text := func(key string) string { value, _ := input[key].(string); return value }
	if text("command") == "view" { // str_replace_editor also shows files.
		return false
	}
	if file := cmp.Or(text("file_path"), text("filePath"), text("path"), text("notebook_path"), text("TargetFile")); file != "" {
		return isWork(file)
	}
	return patchesWork(cmp.Or(text("input"), text("patch"), text("patchText")))
}

// patchHeaders name the files a patch changes, in apply_patch's format and in a
// unified diff.
var patchHeaders = regexp.MustCompile(`(?m)^(?:\*\*\* (?:Add|Update|Delete) File: |\+\+\+ (?:b/)?)([^\t\n]+)`)

func patchesWork(patch string) bool {
	files := patchHeaders.FindAllStringSubmatch(patch, -1)
	return len(files) == 0 || slices.ContainsFunc(files, func(file []string) bool { return isWork(file[1]) })
}

// aside are the names of files that are not the work itself, as a folder or as
// a word of the file's own name: tests, what a model tries things out in, and
// the folders Claude Code and Antigravity keep their plans in.
var aside = toolNames("test", "tests", "spec", "specs", "testdata", "e2e", "tmp", ".tmp", "tmpdir", "temp", "scratch", "probe", "repro", "reproduce", "debug", ".claude", ".gemini")

// isWork reports whether a file is part of the work, as far as its path tells.
// Before a model changes anything, it often writes a test or a script to see how
// the code behaves, so an edit of one does not say that the work has begun. Nor
// does a log, or a path that begins with a variable, such as $TMPDIR.
func isWork(file string) bool {
	file = strings.ReplaceAll(file, `\`, "/")
	folders, name := path.Split(file)
	if strings.HasPrefix(file, "$") || strings.HasPrefix(file, "/dev/") || path.Ext(name) == ".log" || path.Ext(name) == ".out" {
		return false
	}
	for _, folder := range strings.Split(folders, "/") {
		if aside[strings.Trim(strings.ToLower(folder), "_")] {
			return false
		}
	}
	words := strings.FieldsFunc(name, func(r rune) bool { return !unicode.IsLetter(r) })
	return !slices.ContainsFunc(words, func(word string) bool {
		return aside[strings.ToLower(word)] || strings.HasSuffix(word, "Test") || strings.HasSuffix(word, "Tests")
	})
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
	var edited []string
	output := false // whether a step writes down what a program printed
	for _, step := range shellSteps(command, 0) {
		edits, runs := step.work()
		output = runs || output && (step.piped || len(step.words) == 0)
		switch {
		case runs:
			// A script the command wrote and now runs asks how the code behaves.
			edited = slices.DeleteFunc(edited, step.names)
			work.Runs, work.RunsMade = true, work.RunsMade || slices.ContainsFunc(edited, isWork)
		case !output:
			edited = append(edited, edits...)
		}
	}
	work.Makes = slices.ContainsFunc(edited, isWork)
	work.RunsMade = work.RunsMade && work.Makes // What it had edited may have been such a script.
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
	// movers set the work up or tidy it, and write none of it.
	movers = toolNames("git", "mv", "cp", "rm", "mkdir", "rmdir", "touch", "chmod", "chown", "ln", "tar", "unzip", "gunzip", "gzip", "zip", "dd", "truncate", "rsync", "install")
	// installers bring packages, which is neither the work nor a check of it.
	installers = toolNames("pip", "pip3", "pipx", "apt", "apt-get", "apk", "yum", "dnf", "brew", "conda", "mamba", "gem", "corepack", "nvm", "rustup", "tlmgr", "dpkg")
	// managers install with some subcommands and run with the others.
	managers        = toolNames("npm", "yarn", "pnpm", "bun", "cargo", "go", "uv", "poetry", "bundle", "composer")
	installCommands = toolNames("install", "i", "ci", "add", "remove", "update", "upgrade", "get", "mod", "sync", "lock", "fetch", "download", "pip", "init", "create", "venv")
	// inPlace is the flag sed and perl edit a file with, alone or among others.
	inPlace = regexp.MustCompile(`^(?:-[a-z0-9E]*i|--in-place)`)
)

// shellStep is one simple command of a command line.
type shellStep struct {
	words []string
	// writes are the files its output goes into, and input is the text of its
	// here-documents. piped says that it reads the output of the step before.
	writes []string
	input  string
	piped  bool
}

// names reports whether a file is among a step's words, by its own name.
func (s shellStep) names(file string) bool {
	return file != "" && slices.ContainsFunc(s.words, func(word string) bool { return path.Base(word) == path.Base(file) })
}

// work is what a step does: the files it writes, "" for one of the work that it
// changes in place, and whether it runs something. What a program prints into a
// file is its output and no edit.
func (s shellStep) work() (edits []string, runs bool) {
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
	program, script := path.Base(words[0]), strings.Join(words[1:], "\n")+"\n"+s.input
	arguments := slices.DeleteFunc(slices.Clone(words[1:]), func(word string) bool { return strings.HasPrefix(word, "-") })
	sub := ""
	if len(arguments) > 0 {
		sub = arguments[0]
	}
	changes := false
	switch {
	case program == "tee":
		return arguments, false
	case program == "patch", program == "apply_patch", program == "git" && (sub == "apply" || sub == "am"):
		changes = !previewsPatch(program, sub, words[1:]) && patchesWork(script)
	case (program == "sed" || program == "perl") && slices.ContainsFunc(words[1:], inPlace.MatchString):
		wrapped := s.words[:len(s.words)-len(words)]
		changes = editsInPlace(program, words[1:], slices.Contains(wrapped, "xargs"))
	case lookers[program]:
		return s.writes, false
	case movers[program], installers[program], managers[program] && installCommands[sub]:
	default:
		files := scriptWrites(script)
		changes, runs = slices.ContainsFunc(files, isWork), len(files) == 0
	}
	if changes {
		edits = []string{""}
	}
	return edits, runs
}

// previewsPatch checks the original words because arguments omits options.
// After "--" even a word like "--check" names a file.
func previewsPatch(program, sub string, words []string) bool {
	if end := slices.Index(words, "--"); end >= 0 {
		words = words[:end]
	}
	switch {
	case program == "patch":
		return slices.Contains(words, "--dry-run")
	case program == "git" && sub == "apply":
		// --apply asks Git to write even when checking or printing a report.
		return !slices.Contains(words, "--apply") && slices.ContainsFunc(words, func(word string) bool {
			return word == "--check" || word == "--stat" || word == "--numstat" || word == "--summary"
		})
	}
	return false
}

// editsInPlace checks file operands, not the script. Without an explicit
// script option the first positional argument supplies the script.
func editsInPlace(program string, args []string, xargs bool) bool {
	options, haveScript, haveFiles := true, false, false
	for i := 0; i < len(args); i++ {
		arg := args[i]
		if options && strings.HasPrefix(arg, "-") {
			switch {
			case arg == "--":
				options = false
			case program == "sed" && arg == "-i" && i+1 < len(args):
				// BSD sed can take a separate suffix before its script.
				if args[i+1] == "" || !haveScript && strings.HasPrefix(args[i+1], ".") {
					i++
				}
			case arg == "-e", arg == "-f" && program == "sed", arg == "-E" && program == "perl",
				arg == "--expression", arg == "--file":
				haveScript = true
				i++
			case strings.HasPrefix(arg, "-e"), strings.HasPrefix(arg, "--expression="),
				program == "sed" && (strings.HasPrefix(arg, "-f") || strings.HasPrefix(arg, "--file=")),
				program == "perl" && strings.HasPrefix(arg, "-E"):
				haveScript = true
			}
			continue
		}
		if !haveScript {
			haveScript = true
			continue
		}
		haveFiles = true
		// A loop variable can name an existing file.
		if isWork(strings.TrimPrefix(arg, "$")) {
			return true
		}
	}
	return xargs && !haveFiles // xargs supplies the filenames at execution time.
}

// A script on the command line, in Python or for Node, writes a file with one of
// these calls. A path is told when it is written out, in the call or where the
// script gives it a name.
var (
	scriptWrite = regexp.MustCompile(`\bopen\(((?:[^()]|\([^()]*\))*),\s*(?:mode\s*=\s*)?["'](?:[wax]|r\+)[bt+]*["']` +
		`|(\S+)\.write_(?:text|bytes)\(|\b(?:write|append)(?:Text)?File(?:Sync)?\(([^,\n]*)`)
	scriptPath  = regexp.MustCompile(`^\s*(?:[\w.]+\()?["']([^"'\n]+)["']`)
	scriptNamed = regexp.MustCompile(`(\w+)\s*=\s*(?:[\w.]+\()?["']([^"'\n]+)["']`)
)

// scriptWrites are the files that a script on the command line writes, "$" for
// one whose path it does not tell. Models often edit this way, and a script that
// writes checks nothing.
func scriptWrites(script string) (files []string) {
	named := map[string][]string{}
	for _, name := range scriptNamed.FindAllStringSubmatch(script, -1) {
		named[name[1]] = append(named[name[1]], name[2])
	}
	for _, write := range scriptWrite.FindAllStringSubmatch(script, -1) {
		target := write[1] + write[2] + write[3]
		if told := scriptPath.FindStringSubmatch(target); told != nil {
			files = append(files, told[1])
		} else {
			files = append(append(files, "$"), named[strings.TrimSpace(target)]...)
		}
	}
	return files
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
	type heredoc struct {
		tag  string
		step int
	}
	var (
		steps    []shellStep
		step     shellStep
		word     strings.Builder
		inWord   bool
		heredocs []heredoc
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
		if len(step.words) > 0 || len(step.writes) > 0 {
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
			for _, doc := range heredocs {
				start := i
				i = afterHeredoc(command, i, doc.tag)
				if doc.step < len(steps) {
					steps[doc.step].input += command[start:i]
				}
			}
			heredocs = nil
		case strings.HasPrefix(command[i:], "<<") && !strings.HasPrefix(command[i:], "<<<"):
			endWord()
			tag, next := heredocTag(command, i+2)
			heredocs = append(heredocs, heredoc{tag: tag, step: len(steps)})
			i = next
		case c == '>':
			stderr := inWord && word.String() == "2"
			if inWord && isDuration(word.String()) {
				word.Reset()
				inWord = false
			}
			target, next := redirectTarget(command, i)
			if target != "" && !stderr {
				step.writes = append(step.writes, target)
			}
			i = next
		case c == ' ' || c == '\t' || c == '\r':
			endWord()
			i++
		case c == '&' && i+1 < len(command) && command[i+1] == '>':
			endWord()
			i++
		case strings.HasPrefix(command[i:], "||"):
			endStep()
			i += 2
		case strings.IndexByte(";|&()", c) >= 0, (c == '{' || c == '}') && !inWord:
			endStep()
			step.piped = c == '|'
			i++
		default:
			if c == '<' { // An input redirect can touch an option, as in patch --dry-run<fix.patch.
				endWord()
			}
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
