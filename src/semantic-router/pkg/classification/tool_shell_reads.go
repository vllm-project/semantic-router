package classification

import (
	"regexp"
	"strings"
)

// Recognize a small, closed shell grammar. Every stage must be an inspection.
// Never split a general shell script and assume an unknown fragment is safe.
// The original command, cwd and environment remain in the operation key.
var (
	readConnector = regexp.MustCompile(`&&|;|\|`)
	readDirectory = regexp.MustCompile(`^cd[ \t]+[\w./-]+$`)
	readRedirect  = regexp.MustCompile(`[ \t]+2>[ \t]*(?:/dev/null|&1)$`)
	readPath      = regexp.MustCompile(`^[\w./+@-]+$`)
	readRange     = regexp.MustCompile(`^(?:[0-9]+(?:,[0-9]+)?p|'[0-9]+(?:,[0-9]+)?p'|"[0-9]+(?:,[0-9]+)?p")$`)
	readCount     = regexp.MustCompile(`^-?[0-9]+$`)
	readListing   = regexp.MustCompile(`^-[laAdhrtS1]+$`)
	readSearch    = regexp.MustCompile(`^-[inFvwxEcHhl]+$`)
	readPattern   = regexp.MustCompile(`^(?:[\w./+@-]+|'[\w./+@-]+'|"[\w./+@-]+")$`)
	readPackage   = regexp.MustCompile(`^(?:/(?:[\w.+-]+/)*)?pip(?:[0-9]+(?:\.[0-9]+)?)?$`)
)

func boundedReadSequence(command string) bool {
	// Limit both the scan and the number of stages in a recognized command.
	const maxStages = 16
	if len(command) > 4096 || strings.ContainsAny(command, "\r\n") {
		return false
	}
	stages := readConnector.FindAllStringIndex(command, maxStages)
	if len(stages) == maxStages {
		return false
	}
	start := 0
	piped := false
	for i, sep := range stages {
		part := strings.TrimSpace(command[start:sep[0]])
		operator := command[sep[0]:sep[1]]
		changeDirectory := i == 0 && operator == "&&" && readDirectory.MatchString(part)
		if !changeDirectory && !boundedReadStage(part, piped) {
			return false
		}
		piped = operator == "|"
		start = sep[1]
	}
	return boundedReadStage(strings.TrimSpace(command[start:]), piped)
}

func boundedReadStage(stage string, piped bool) bool {
	words := strings.Fields(readRedirect.ReplaceAllString(stage, ""))
	if len(words) == 0 {
		return false
	}
	args := words[1:]
	switch words[0] {
	case "cat":
		if len(args) > 0 && args[0] == "-n" {
			args = args[1:]
		}
	case "ls":
		for len(args) > 0 && readListing.MatchString(args[0]) {
			args = args[1:]
		}
		return readOperands(args)
	case "head", "tail":
		if len(args) > 1 && args[0] == "-n" && readCount.MatchString(args[1]) {
			args = args[2:]
		} else if len(args) > 0 && strings.HasPrefix(args[0], "-") && readCount.MatchString(args[0]) {
			args = args[1:]
		}
	case "sed":
		if len(args) < 2 || args[0] != "-n" || !readRange.MatchString(args[1]) {
			return false
		}
		args = args[2:]
	case "grep", "rg":
		for len(args) > 0 && readSearch.MatchString(args[0]) {
			args = args[1:]
		}
		if len(args) == 0 || !readPattern.MatchString(args[0]) || strings.HasPrefix(strings.Trim(args[0], "'\""), "-") {
			return false
		}
		args = args[1:]
	default:
		return readPackage.MatchString(words[0]) && len(args) == 1 && args[0] == "list"
	}
	return (piped || len(args) > 0) && readOperands(args)
}

func readOperands(args []string) bool {
	for _, arg := range args {
		if strings.HasPrefix(arg, "-") || !readPath.MatchString(arg) {
			return false
		}
	}
	return true
}
