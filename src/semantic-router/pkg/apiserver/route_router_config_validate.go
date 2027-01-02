//go:build !windows

package apiserver

import (
	"fmt"
	"net/http"
	"os"
	"strings"
	"time"

	"gopkg.in/yaml.v3"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
)

// RouterConfigValidateRequest is the JSON body for a side-effect-free router
// config validation and optional active-versus-candidate diff request.
type RouterConfigValidateRequest struct {
	// YAML is the candidate router config YAML payload.
	YAML string `json:"yaml"`
	// CompareToActive requests a bounded, redacted diff against the active config.
	CompareToActive bool `json:"compare_to_active,omitempty"`
}

// RouterConfigValidateResponse is the JSON response from POST /api/v1/config/validate.
type RouterConfigValidateResponse struct {
	Valid           bool                `json:"valid"`
	ContractVersion string              `json:"contract_version"`
	NormalizedYAML  string              `json:"normalized_yaml"`
	Errors          []config.Diagnostic `json:"errors"`
	// Warnings are the findings the Router logs when it loads the document.
	Warnings []config.Diagnostic `json:"warnings"`
	Diff     *config.ConfigDiff  `json:"diff,omitempty"`
}

type routerConfigValidateErrorResponse struct {
	Error           managementErrorDetail `json:"error"`
	Valid           bool                  `json:"valid"`
	ContractVersion string                `json:"contract_version"`
	NormalizedYAML  string                `json:"normalized_yaml"`
	Errors          []config.Diagnostic   `json:"errors"`
	Warnings        []config.Diagnostic   `json:"warnings"`
	Diff            *config.ConfigDiff    `json:"diff,omitempty"`
}

func (s *ClassificationAPIServer) handleConfigValidate(
	w http.ResponseWriter,
	r *http.Request,
) {
	var req RouterConfigValidateRequest
	if err := s.parseStrictJSONRequest(r, &req); err != nil {
		s.writeJSONRequestError(w, err)
		return
	}
	if strings.TrimSpace(req.YAML) == "" {
		s.writeErrorResponse(w, http.StatusBadRequest, "INVALID_INPUT", "YAML content is required")
		return
	}

	var activeDoc map[string]any
	if req.CompareToActive {
		var err error
		activeDoc, err = s.readActiveConfigDocumentForDiff()
		if err != nil {
			if os.IsNotExist(err) {
				s.writeErrorResponse(
					w,
					http.StatusConflict,
					"ACTIVE_CONFIG_UNAVAILABLE",
					"Active router configuration is unavailable for comparison",
				)
				return
			}
			s.writeErrorResponse(
				w,
				http.StatusInternalServerError,
				"READ_ERROR",
				fmt.Sprintf("Failed to read active config: %v", err),
			)
			return
		}
	}

	candidateDoc, decodeErr := decodeYAMLDocument([]byte(req.YAML))
	if decodeErr != nil {
		msg := scrubSecretsInErrorMessage(decodeErr.Error())
		s.writeJSONResponse(w, http.StatusBadRequest, routerConfigValidateErrorResponse{
			Error: managementErrorDetail{
				Code:      "YAML_PARSE_ERROR",
				Message:   msg,
				Timestamp: time.Now().UTC().Format(time.RFC3339),
				RequestID: w.Header().Get(managementRequestIDHeader),
			},
			Valid:           false,
			ContractVersion: config.ValidationContractVersionV1,
			NormalizedYAML:  "",
			Errors: []config.Diagnostic{{
				Code:     config.DiagnosticCodeYAMLParseError,
				Severity: config.DiagnosticSeverityError,
				Stage:    config.DiagnosticStageParse,
				Message:  msg,
			}},
			Warnings: []config.Diagnostic{},
		})
		return
	}

	normalized, warnings, evalErrs := config.EvaluateYAMLBytes([]byte(req.YAML))
	var diff *config.ConfigDiff
	if req.CompareToActive {
		diff = config.DiffDocuments(activeDoc, candidateDoc, config.MaxDiffEntries)
	}

	if len(evalErrs) > 0 {
		scrubbedErrs := scrubDiagnostics(evalErrs)
		messages := make([]string, 0, len(scrubbedErrs))
		for _, diag := range scrubbedErrs {
			messages = append(messages, diag.Message)
		}
		summary := scrubSecretsInErrorMessage("config validation failed: " + strings.Join(messages, "; "))
		s.writeJSONResponse(w, http.StatusUnprocessableEntity, routerConfigValidateErrorResponse{
			Error: managementErrorDetail{
				Code:      "CONFIG_VALIDATION_ERROR",
				Message:   summary,
				Timestamp: time.Now().UTC().Format(time.RFC3339),
				RequestID: w.Header().Get(managementRequestIDHeader),
			},
			Valid:           false,
			ContractVersion: config.ValidationContractVersionV1,
			NormalizedYAML:  "",
			Errors:          scrubbedErrs,
			Warnings:        scrubDiagnostics(warnings),
			Diff:            diff,
		})
		return
	}

	redacted, err := redactNormalizedConfigYAML(normalized)
	if err != nil {
		s.writeErrorResponse(
			w,
			http.StatusInternalServerError,
			"REDACTION_ERROR",
			err.Error(),
		)
		return
	}

	s.writeJSONResponse(w, http.StatusOK, RouterConfigValidateResponse{
		Valid:           true,
		ContractVersion: config.ValidationContractVersionV1,
		NormalizedYAML:  string(redacted),
		Errors:          []config.Diagnostic{},
		Warnings:        scrubDiagnostics(warnings),
		Diff:            diff,
	})
}

func (s *ClassificationAPIServer) readActiveConfigDocumentForDiff() (map[string]any, error) {
	if s.configPath == "" {
		return nil, os.ErrNotExist
	}
	paths := resolveConfigPersistencePaths(s.configPath)
	data, err := readPersistedSourceConfig(paths.sourcePath)
	if err != nil {
		return nil, err
	}
	return decodeYAMLDocument(data)
}

func scrubDiagnostics(items []config.Diagnostic) []config.Diagnostic {
	if len(items) == 0 {
		return []config.Diagnostic{}
	}
	out := make([]config.Diagnostic, len(items))
	for i, item := range items {
		item.Message = scrubSecretsInErrorMessage(item.Message)
		out[i] = item
	}
	return out
}

func redactNormalizedConfigYAML(
	normalized []byte,
) ([]byte, error) {
	var value interface{}
	if err := yaml.Unmarshal(normalized, &value); err != nil {
		return nil, fmt.Errorf("failed to decode normalized config: %w", err)
	}
	// Validation accepts caller-controlled api_key_env names. Never return
	// resolved process credentials, even to principals that can view the active
	// config's secrets.
	redacted := redactSensitiveConfigValue(value)
	result, err := yaml.Marshal(redacted)
	if err != nil {
		return nil, fmt.Errorf("failed to encode redacted config: %w", err)
	}
	return result, nil
}
