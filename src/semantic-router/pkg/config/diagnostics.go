package config

import (
	"errors"
	"fmt"
	"reflect"
	"regexp"
	"sort"
	"strings"

	"gopkg.in/yaml.v3"
)

// Canonical config validation and dry-run diagnostic contract identifiers.
const (
	ValidationContractVersionV1 = "v1"

	DiagnosticSeverityError   = "error"
	DiagnosticSeverityWarning = "warning"

	DiagnosticStageParse     = "parse"
	DiagnosticStageNormalize = "normalize"
	DiagnosticStageResolve   = "resolve"
	DiagnosticStageValidate  = "validate"

	DiagnosticCodeYAMLParseError      = "YAML_PARSE_ERROR"
	DiagnosticCodeCanonicalRequired   = "CANONICAL_CONFIG_REQUIRED"
	DiagnosticCodeDeprecatedField     = "DEPRECATED_CONFIG_FIELD"
	DiagnosticCodeUnknownField        = "CONFIG_UNKNOWN_FIELD"
	DiagnosticCodeUnresolvedReference = "CONFIG_UNRESOLVED_REFERENCE"
	DiagnosticCodeDependencyCycle     = "CONFIG_DEPENDENCY_CYCLE"
	DiagnosticCodeCapabilityMismatch  = "CONFIG_CAPABILITY_MISMATCH"
	DiagnosticCodeQuorumInvalid       = "CONFIG_QUORUM_INVALID"
	DiagnosticCodeBudgetInvalid       = "CONFIG_BUDGET_INVALID"
	DiagnosticCodeFallbackInvalid     = "CONFIG_FALLBACK_INVALID"
	DiagnosticCodeConflict            = "CONFIG_CONFLICT"
	DiagnosticCodeConfigValidation    = "CONFIG_VALIDATION_ERROR"
)

// Diagnostic is a structured, versioned validation finding produced by the
// canonical config loader without expanding environment secrets or touching disk.
type Diagnostic struct {
	Code     string `json:"code"`
	Severity string `json:"severity"`
	Stage    string `json:"stage"`
	Resource string `json:"resource,omitempty"`
	Recipe   string `json:"recipe,omitempty"`
	Field    string `json:"field,omitempty"`
	Message  string `json:"message"`
}

var (
	unknownFieldPathPattern = regexp.MustCompile(`unknown field "([^"]+)" in ([^;]+)`)
	recipeNamePattern       = regexp.MustCompile(`(?:recipes\[([^\]]+)\]|recipe\s+["']([^"']+)["'])`)
	decisionNamePattern     = regexp.MustCompile(`(?:decisions\["([^"]+)"\]|decision\s+['"]([^'"]+)['"])`)
	recipeDecisionPrefix    = regexp.MustCompile(`recipes\[[^\]]+\]\.decisions\["[^"]+"\]`)
)

// EvaluateYAMLBytes validates a canonical YAML document without expanding
// environment variables or performing any filesystem or global state mutations.
// On success it returns the normalized YAML bytes and any non-fatal warnings.
// On failure it returns one or more structured diagnostics.
func EvaluateYAMLBytes(data []byte) ([]byte, []Diagnostic, []Diagnostic) {
	warnings := []Diagnostic{}

	doc, err := DecodeDocument(data)
	if err != nil {
		return nil, warnings, []Diagnostic{{
			Code:     DiagnosticCodeYAMLParseError,
			Severity: DiagnosticSeverityError,
			Stage:    DiagnosticStageParse,
			Message:  fmt.Sprintf("failed to decode YAML document: %v", err),
		}}
	}

	rawYAML, err := yaml.Marshal(doc)
	if err != nil {
		return nil, warnings, []Diagnostic{{
			Code:     DiagnosticCodeConfigValidation,
			Severity: DiagnosticSeverityError,
			Stage:    DiagnosticStageNormalize,
			Message:  fmt.Sprintf("failed to encode router config update: %v", err),
		}}
	}

	normalized, evalWarnings, evalErrs := evaluateNormalizedYAMLBytes(rawYAML)
	return normalized, evalWarnings, evalErrs
}

func evaluateNormalizedYAMLBytes(data []byte) ([]byte, []Diagnostic, []Diagnostic) {
	warnings := []Diagnostic{}

	formData, formWarnings, err := applyConfigForms(data, configForms)
	for _, w := range formWarnings {
		warnings = append(warnings, Diagnostic{
			Code:     w.Code,
			Severity: DiagnosticSeverityWarning,
			Stage:    DiagnosticStageNormalize,
			Field:    w.Field,
			Message:  w.Message,
		})
	}
	if err != nil {
		return nil, warnings, []Diagnostic{classifyDiagnosticError(err, DiagnosticStageNormalize)}
	}

	raw, err := parseRawConfigMap(formData)
	if err != nil {
		return nil, warnings, []Diagnostic{classifyDiagnosticError(err, DiagnosticStageParse)}
	}

	if err = validateAndNormalizeRawConfig(raw); err != nil {
		return nil, warnings, []Diagnostic{classifyDiagnosticError(err, DiagnosticStageNormalize)}
	}

	if !isCanonicalConfig(raw) {
		return nil, warnings, []Diagnostic{classifyDiagnosticError(canonicalConfigRequiredError(raw), DiagnosticStageNormalize)}
	}

	unknown := collectUnknownFields(raw, reflect.TypeOf(CanonicalConfig{}))
	if len(unknown) > 0 {
		sort.Strings(unknown)
		diags := make([]Diagnostic, 0, len(unknown))
		for _, item := range unknown {
			field := extractUnknownFieldPath(item)
			diags = append(diags, Diagnostic{
				Code:     DiagnosticCodeUnknownField,
				Severity: DiagnosticSeverityError,
				Stage:    DiagnosticStageValidate,
				Field:    field,
				Message:  item,
			})
		}
		return nil, warnings, diags
	}

	expandedData, err := yaml.Marshal(raw)
	if err != nil {
		return nil, warnings, []Diagnostic{{
			Code:     DiagnosticCodeConfigValidation,
			Severity: DiagnosticSeverityError,
			Stage:    DiagnosticStageNormalize,
			Message:  fmt.Sprintf("failed to marshal normalized config input: %v", err),
		}}
	}

	cfg, err := parseCanonicalConfigPayload(expandedData, raw, true)
	if err != nil {
		return nil, warnings, []Diagnostic{classifyDiagnosticError(err, DiagnosticStageNormalize)}
	}

	if err = finalizeParsedConfig(cfg); err != nil {
		return nil, warnings, []Diagnostic{classifyDiagnosticError(err, DiagnosticStageValidate)}
	}

	for _, w := range Warnings(cfg) {
		warnings = append(warnings, Diagnostic{
			Code:     w.Code,
			Severity: DiagnosticSeverityWarning,
			Stage:    DiagnosticStageValidate,
			Field:    w.Field,
			Message:  w.Message,
		})
	}

	return data, warnings, []Diagnostic{}
}

func classifyDiagnosticError(err error, defaultStage string) Diagnostic {
	var located *LocatedError
	if errors.As(err, &located) {
		code := DiagnosticCodeDeprecatedField
		switch {
		case located.Code == CodeRemovedSection:
			code = DiagnosticCodeCanonicalRequired
		case strings.HasPrefix(located.Code, "removed_"):
			code = DiagnosticCodeDeprecatedField
		case located.Code == CodeOutputCapabilityMissing || located.Code == CodeInputModalityUnsupported:
			code = DiagnosticCodeCapabilityMismatch
		case located.Code == CodeDuplicateToolName:
			code = DiagnosticCodeConflict
		case located.Code != "":
			code = strings.ToUpper(located.Code)
		}
		stage := defaultStage
		if code == DiagnosticCodeCapabilityMismatch || code == DiagnosticCodeConflict {
			stage = DiagnosticStageValidate
		}
		return Diagnostic{
			Code:     code,
			Severity: DiagnosticSeverityError,
			Stage:    stage,
			Resource: inferDiagnosticResource(located.Path, located.Message),
			Recipe:   extractRecipeName(located.Path),
			Field:    located.Path,
			Message:  err.Error(),
		}
	}

	msg := err.Error()
	lower := strings.ToLower(msg)
	stage := defaultStage
	code := DiagnosticCodeConfigValidation

	switch {
	case strings.Contains(lower, "unknown field"):
		code = DiagnosticCodeUnknownField
		stage = DiagnosticStageValidate
	case strings.Contains(lower, "canonical v0.5") || strings.Contains(lower, "unexpected top-level keys"):
		code = DiagnosticCodeCanonicalRequired
		stage = DiagnosticStageNormalize
	case strings.Contains(lower, "deprecated") || strings.Contains(lower, "no longer supported"):
		code = DiagnosticCodeDeprecatedField
		stage = DiagnosticStageNormalize
	case strings.Contains(lower, "dependency cycle") || strings.Contains(lower, "circular"):
		code = DiagnosticCodeDependencyCycle
		stage = DiagnosticStageResolve
	case strings.Contains(lower, "quorum_fallback_target") || strings.Contains(lower, "fallback"):
		code = DiagnosticCodeFallbackInvalid
		stage = DiagnosticStageValidate
	case strings.Contains(lower, "quorum") || strings.Contains(lower, "min_usable") || strings.Contains(lower, "min_successful_responses"):
		code = DiagnosticCodeQuorumInvalid
		stage = DiagnosticStageValidate
	case strings.Contains(lower, "budget") || strings.Contains(lower, "max_calls") || strings.Contains(lower, "max_upstream_calls") || strings.Contains(lower, "upstream calls"):
		code = DiagnosticCodeBudgetInvalid
		stage = DiagnosticStageValidate
	case strings.Contains(lower, "capability") || strings.Contains(lower, "capabilities") || strings.Contains(lower, "modality"):
		code = DiagnosticCodeCapabilityMismatch
		stage = DiagnosticStageValidate
	case strings.Contains(lower, "conflict") || strings.Contains(lower, "duplicate") || strings.Contains(lower, "collides") || strings.Contains(lower, "ambiguous"):
		code = DiagnosticCodeConflict
		stage = DiagnosticStageValidate
	case strings.Contains(lower, "unknown signal") ||
		strings.Contains(lower, "unknown decision") ||
		strings.Contains(lower, "unknown model") ||
		strings.Contains(lower, "unknown recipe") ||
		strings.Contains(lower, "unknown provider") ||
		strings.Contains(lower, "references unknown") ||
		strings.Contains(lower, "not found in providers.models") ||
		strings.Contains(lower, "not declared") ||
		strings.Contains(lower, "undeclared") ||
		strings.Contains(lower, "unresolved") ||
		strings.Contains(lower, "does not exist"):
		code = DiagnosticCodeUnresolvedReference
		stage = DiagnosticStageResolve
	}

	return Diagnostic{
		Code:     code,
		Severity: DiagnosticSeverityError,
		Stage:    stage,
		Resource: inferDiagnosticResource("", msg),
		Recipe:   extractRecipeName(msg),
		Field:    extractDiagnosticField(msg),
		Message:  msg,
	}
}

func extractUnknownFieldPath(item string) string {
	m := unknownFieldPathPattern.FindStringSubmatch(item)
	if len(m) == 3 {
		return strings.TrimSpace(m[2])
	}
	return ""
}

func extractRecipeName(text string) string {
	m := recipeNamePattern.FindStringSubmatch(text)
	if len(m) < 3 {
		return ""
	}
	if m[1] != "" {
		return strings.Trim(m[1], `"'`)
	}
	return m[2]
}

func inferDiagnosticResource(path, msg string) string {
	if strings.HasPrefix(path, "recipes[") {
		return "recipe"
	}
	combined := strings.ToLower(path + " " + msg)
	switch {
	case decisionNamePattern.MatchString(msg) || strings.Contains(combined, "decision"):
		return "decision"
	case strings.Contains(combined, "providers.models") || strings.Contains(combined, "model"):
		return "model"
	case strings.Contains(combined, "signal") || strings.Contains(combined, "projection"):
		return "signal"
	case strings.Contains(combined, "plugin"):
		return "plugin"
	case strings.Contains(combined, "listener"):
		return "listener"
	case strings.Contains(combined, "entrypoint"):
		return "entrypoint"
	case strings.Contains(combined, "recipe"):
		return "recipe"
	default:
		return "routing"
	}
}

func extractDiagnosticField(msg string) string {
	if idx := strings.Index(msg, "algorithm.fusion.quorum_fallback_target"); idx >= 0 {
		return "algorithm.fusion.quorum_fallback_target"
	}
	if prefix := recipeDecisionPrefix.FindString(msg); prefix != "" {
		return prefix
	}
	if idx := strings.Index(msg, "global.router."); idx >= 0 {
		rest := msg[idx:]
		if end := strings.IndexAny(rest, ": \t\n"); end > 0 {
			return rest[:end]
		}
		return rest
	}
	return ""
}
