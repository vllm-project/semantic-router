package config

import (
	"slices"
	"strings"
)

// Projections contains derived routing constructs that coordinate or synthesize
// routing outputs from base signals without redefining the detector surface.
type Projections struct {
	Partitions []ProjectionPartition `yaml:"partitions,omitempty"`
	Scores     []ProjectionScore     `yaml:"scores,omitempty"`
	Mappings   []ProjectionMapping   `yaml:"mappings,omitempty"`
}

// ProjectionPartition declares a mutually exclusive partition over existing
// domain signals.
type ProjectionPartition struct {
	Name        string   `yaml:"name"`
	Semantics   string   `yaml:"semantics"`
	Temperature float64  `yaml:"temperature,omitempty"`
	Members     []string `yaml:"members"`
	Default     string   `yaml:"default,omitempty"`
}

// ProjectionScore computes a continuous derived score from existing signals.
type ProjectionScore struct {
	Name   string                 `yaml:"name"`
	Method string                 `yaml:"method"`
	Inputs []ProjectionScoreInput `yaml:"inputs"`
}

// ProjectionScoreInput defines one weighted signal contribution.
type ProjectionScoreInput struct {
	Type        string  `yaml:"type"`
	Name        string  `yaml:"name,omitempty"`
	Weight      float64 `yaml:"weight"`
	ValueSource string  `yaml:"value_source,omitempty"`
	// Match is the binary value of a matched signal; omitted means 1, so an
	// explicit 0 stays 0.
	Match *float64 `yaml:"match,omitempty"`
	Miss  float64  `yaml:"miss,omitempty"`
}

// ProjectionCatalogEntry is the canonical public identity for one projection
// collection under routing.projections.
type ProjectionCatalogEntry struct {
	Collection  string `json:"collection"`
	DisplayName string `json:"display_name"`
}

var projectionCatalog = []ProjectionCatalogEntry{
	{Collection: "partitions", DisplayName: "Partitions"},
	{Collection: "scores", DisplayName: "Scores"},
	{Collection: "mappings", DisplayName: "Mappings"},
}

// ProjectionCatalog returns every supported derived-routing collection.
func ProjectionCatalog() []ProjectionCatalogEntry {
	return append([]ProjectionCatalogEntry(nil), projectionCatalog...)
}

// ProjectionInputImageFeatures reads built-in current-turn image evidence.
const ProjectionInputImageFeatures = "image_features"

// imageFeatureNames lists the image_features inputs in evidence order.
var imageFeatureNames = []string{
	"blur", "edge_density", "skew", "blankness", "small_dimensions", "low_contrast", "sparsity",
	"noise", "block_artifacts", "glare", "uneven_lighting", "mixed_sharpness", "grayscale_entropy",
}

func ImageFeatureNames() []string {
	return append([]string(nil), imageFeatureNames...)
}

func IsImageFeatureProjectionInput(name, source string) bool {
	return slices.Contains(imageFeatureNames, name) && strings.EqualFold(strings.TrimSpace(source), ProjectionValueSourceRaw)
}

var supportedProjectionInputTypes = []string{
	ProjectionInputImageFeatures,
	SignalTypeKeyword,
	SignalTypeDomain,
	SignalTypeFactCheck,
	SignalTypeUserFeedback,
	SignalTypeLanguage,
	SignalTypeContext,
	SignalTypeComplexity,
	SignalTypeModality,
	SignalTypeAuthz,
	SignalTypeJailbreak,
	SignalTypeSafety,
	SignalTypePII,
	SignalTypeTurnRelation,
	SignalTypeConversation,
	SignalTypeInputModality,
	SignalTypeSystemOne,
	SignalTypeProjection,
}

// SupportedProjectionInputTypes returns the exact signal and derived-value
// vocabulary accepted by projection score inputs.
func SupportedProjectionInputTypes() []string {
	return append([]string(nil), supportedProjectionInputTypes...)
}

func isProjectionInputTypeSupported(signalType string) bool {
	for _, supported := range supportedProjectionInputTypes {
		if signalType == supported {
			return true
		}
	}
	return false
}

// Projection input value sources are shared by runtime validation, DSL
// validation, and projection execution. Keeping the vocabulary here prevents
// those surfaces from drifting as new signal types are introduced.
const (
	ProjectionValueSourceScore      = "score"
	ProjectionValueSourceBinary     = "binary"
	ProjectionValueSourceConfidence = "confidence"
	ProjectionValueSourceRaw        = "raw"
)

// Projection mapping methods control how matching output bands are selected
// when a score is projected into named outputs.
const (
	// ProjectionMappingMethodThresholdBands emits the first matching output band
	// (first-hit). It is the default behavior when method is unset.
	ProjectionMappingMethodThresholdBands = "threshold_bands"
	// ProjectionMappingMethodMultiEmit emits every matching output band, so
	// orthogonal policy tags can propagate simultaneously from one mapping.
	ProjectionMappingMethodMultiEmit = "multi_emit"
)

// ProjectionMapping projects a score into named routing outputs.
type ProjectionMapping struct {
	Name        string                        `yaml:"name"`
	Source      string                        `yaml:"source"`
	Method      string                        `yaml:"method"`
	Calibration *ProjectionMappingCalibration `yaml:"calibration,omitempty"`
	Outputs     []ProjectionMappingOutput     `yaml:"outputs"`
}

// ProjectionMappingCalibration controls confidence generation for matched
// threshold bands.
type ProjectionMappingCalibration struct {
	Method string  `yaml:"method"`
	Slope  float64 `yaml:"slope,omitempty"`
}

// ProjectionMappingOutput is one named band produced by a mapping.
type ProjectionMappingOutput struct {
	Name string   `yaml:"name"`
	LT   *float64 `yaml:"lt,omitempty"`
	LTE  *float64 `yaml:"lte,omitempty"`
	GT   *float64 `yaml:"gt,omitempty"`
	GTE  *float64 `yaml:"gte,omitempty"`
}
