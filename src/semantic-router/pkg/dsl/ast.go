package dsl

import (
	"fmt"

	"github.com/alecthomas/participle/v2/lexer"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
)

// Position represents a source location.
type Position struct {
	Line   int
	Column int
}

func (p Position) String() string {
	return fmt.Sprintf("line %d, column %d", p.Line, p.Column)
}

// posFromLexer converts a participle lexer.Position to our Position.
func posFromLexer(p lexer.Position) Position {
	return Position{Line: p.Line, Column: p.Column}
}

// ---------- Participle Grammar AST (raw parse tree) ----------

// rawProgram is the root parse node.
type rawProgram struct {
	Pos     lexer.Position
	Entries []*rawTopLevel `parser:"@@*"`
}

// rawTopLevel is a union for top-level declarations.
type rawTopLevel struct {
	Pos          lexer.Position
	Routing      *rawRoutingDecl      `parser:"  @@"`
	Entrypoint   *rawEntrypointDecl   `parser:"| @@"`
	Recipe       *rawRecipeDecl       `parser:"| @@"`
	Signal       *rawSignalDecl       `parser:"| @@"`
	Projection   *rawProjectionDecl   `parser:"| @@"`
	Route        *rawRouteDecl        `parser:"| @@"`
	DecisionTree *rawDecisionTreeDecl `parser:"| @@"`
	Model        *rawModelDecl        `parser:"| @@"`
	Plugin       *rawPluginDecl       `parser:"| @@"`
	TestBlock    *rawTestBlockDecl    `parser:"| @@"`
}

// rawRoutingDecl configures the ordering strategy for the current routing
// scope. At the top level it describes the default profile; inside RECIPE it
// applies only to that recipe.
type rawRoutingDecl struct {
	Pos    lexer.Position
	Fields []*FieldEntry `parser:"'ROUTING' '{' @@* '}'"`
}

// rawEntrypointDecl binds one or more request-facing model IDs to a recipe.
type rawEntrypointDecl struct {
	Pos    lexer.Position
	Fields []*FieldEntry `parser:"'ENTRYPOINT' '{' @@* '}'"`
}

// rawRecipeDecl owns a complete, isolated routing program. MODEL declarations
// intentionally remain top-level because the runtime model catalog is shared.
type rawRecipeDecl struct {
	Pos  lexer.Position
	Name string            `parser:"'RECIPE' @(Ident | String)"`
	Opts []*RouteOpt       `parser:"( '(' @@* ')' )?"`
	Body []*rawRecipeEntry `parser:"'{' @@* '}'"`
}

type rawRecipeEntry struct {
	Pos          lexer.Position
	Routing      *rawRoutingDecl      `parser:"  @@"`
	Signal       *rawSignalDecl       `parser:"| @@"`
	Projection   *rawProjectionDecl   `parser:"| @@"`
	Route        *rawRouteDecl        `parser:"| @@"`
	DecisionTree *rawDecisionTreeDecl `parser:"| @@"`
	Plugin       *rawPluginDecl       `parser:"| @@"`
	TestBlock    *rawTestBlockDecl    `parser:"| @@"`
}

// rawTestBlockDecl: TEST <name> { entries... }
type rawTestBlockDecl struct {
	Pos     lexer.Position
	Name    string              `parser:"'TEST' @(Ident | String)"`
	Entries []*rawTestEntryDecl `parser:"'{' @@* '}'"`
}

// rawTestEntryDecl: "query" -> route_name
type rawTestEntryDecl struct {
	Pos       lexer.Position
	Query     string `parser:"@String"`
	RouteName string `parser:"Arrow @(Ident | String)"`
}

// rawSignalDecl: SIGNAL <type> <name> { fields... }
type rawSignalDecl struct {
	Pos        lexer.Position
	EndPos     lexer.Position
	SignalType string        `parser:"'SIGNAL' @Ident"`
	Name       string        `parser:"@(Ident | String)"`
	Fields     []*FieldEntry `parser:"'{' @@* '}'"`
}

// rawProjectionDecl: PROJECTION <partition|score|mapping> <name> { fields... }
type rawProjectionDecl struct {
	Pos    lexer.Position
	Kind   string        `parser:"'PROJECTION' @('partition' | 'score' | 'mapping')"`
	Name   string        `parser:"@(Ident | String)"`
	Fields []*FieldEntry `parser:"'{' @@* '}'"`
}

// rawRouteDecl: ROUTE <name> (opts...) { body... }
type rawRouteDecl struct {
	Pos  lexer.Position
	Name string          `parser:"'ROUTE' @(Ident | String)"`
	Opts []*RouteOpt     `parser:"( '(' @@* ')' )?"`
	Body []*rawRouteItem `parser:"'{' @@* '}'"`
}

// rawDecisionTreeDecl: DECISION_TREE <name> { IF ... ELSE IF ... ELSE ... }
type rawDecisionTreeDecl struct {
	Pos     lexer.Position
	Name    string                     `parser:"'DECISION_TREE' @(Ident | String)"`
	If      *rawDecisionTreeIfBranch   `parser:"'{' @@"`
	ElseIfs []*rawDecisionTreeIfBranch `parser:"@@*"`
	Else    *rawDecisionTreeElseBranch `parser:"@@ '}'"`
}

// rawDecisionTreeIfBranch represents IF/ELSE IF branches inside DECISION_TREE.
type rawDecisionTreeIfBranch struct {
	Pos       lexer.Position
	Condition *BoolExprTop           `parser:"( 'IF' | 'ELSE' 'IF' ) @@"`
	Body      []*rawDecisionTreeItem `parser:"'{' @@* '}'"`
}

// rawDecisionTreeElseBranch represents the terminal ELSE branch.
type rawDecisionTreeElseBranch struct {
	Pos  lexer.Position
	Body []*rawDecisionTreeItem `parser:"'ELSE' '{' @@* '}'"`
}

// rawDecisionTreeItem is a route-like statement inside one DECISION_TREE branch.
type rawDecisionTreeItem struct {
	Pos          lexer.Position
	Tokens       []lexer.Token
	Name         *string              `parser:"  'NAME' @(Ident | String)"`
	Description  *string              `parser:"| 'DESCRIPTION' @String"`
	Tier         *int                 `parser:"| 'TIER' @Int"`
	Model        *rawModelList        `parser:"| 'MODEL' @@"`
	Algorithm    *rawAlgoSpec         `parser:"| 'ALGORITHM' @@"`
	Plugin       *rawPluginRef        `parser:"| 'PLUGIN' @@"`
	CandidateFor *rawCandidateForDecl `parser:"| @@"`
	Retention    *rawRetentionDecl    `parser:"| @@"`
	Output       *rawOutputDecl       `parser:"| @@"`
}

// rawRetentionDecl: RETENTION { fields... }, the decision's retention. The
// grammar accepts any field so the validator can name an unknown one.
type rawRetentionDecl struct {
	Pos    lexer.Position
	Fields []*FieldEntry `parser:"'RETENTION' '{' @@* '}'"`
}

// rawOutputDecl: OUTPUT { kind: ..., action: ... }, the decision's output
// contract. The grammar accepts any field so the validator can name an
// unknown one.
type rawOutputDecl struct {
	Pos    lexer.Position
	Fields []*FieldEntry `parser:"'OUTPUT' '{' @@* '}'"`
}

// rawModelDecl: MODEL <name> { fields... }
type rawModelDecl struct {
	Pos    lexer.Position
	Name   string        `parser:"'MODEL' @(Ident | String)"`
	Fields []*FieldEntry `parser:"'{' @@* '}'"`
}

// RouteOpt: key = value inside route header parens
type RouteOpt struct {
	Pos   lexer.Position
	Key   string `parser:"@Ident '='"`
	Value *Val   `parser:"@@ ','?"`
}

// rawRouteItem: a single element inside a route body
type rawRouteItem struct {
	Pos          lexer.Position
	Tokens       []lexer.Token
	Priority     *int                 `parser:"  'PRIORITY' @Int"`
	Tier         *int                 `parser:"| 'TIER' @Int"`
	When         *BoolExprTop         `parser:"| 'WHEN' @@"`
	Model        *rawModelList        `parser:"| 'MODEL' @@"`
	Algorithm    *rawAlgoSpec         `parser:"| 'ALGORITHM' @@"`
	Plugin       *rawPluginRef        `parser:"| 'PLUGIN' @@"`
	Description  *string              `parser:"| 'DESCRIPTION' @String"`
	Action       *rawActionDecl       `parser:"| 'ACTION' @@"`
	CandidateFor *rawCandidateForDecl `parser:"| @@"`
	Retention    *rawRetentionDecl    `parser:"| @@"`
	Output       *rawOutputDecl       `parser:"| @@"`
}

// rawActionDecl: ACTION <type> <destination>, e.g. ACTION route "safe-model".
type rawActionDecl struct {
	Pos         lexer.Position
	Type        string `parser:"@Ident"`
	Destination string `parser:"@(Ident | String)"`
}

// rawCandidateForDecl: FOR <var> IN decision.candidates|[models...] { body... }
type rawCandidateForDecl struct {
	Pos    lexer.Position
	Var    string                       `parser:"'FOR' @Ident"`
	Source *rawCandidateIterationSource `parser:"'IN' @@"`
	Body   []*rawCandidateIterationItem `parser:"'{' @@* '}'"`
}

// rawCandidateIterationSource is either the current decision candidate set or
// an explicit bounded model list.
type rawCandidateIterationSource struct {
	Ref    *string       `parser:"  @(Ident | String)"`
	Models *rawModelList `parser:"| '[' @@ ']'"`
}

// rawCandidateIterationItem is a structured output inside a bounded candidate
// iteration block. The initial surface only feeds MODEL outputs back into the
// existing decision model-ref contract.
type rawCandidateIterationItem struct {
	Pos   lexer.Position
	Model *rawModelList `parser:"'MODEL' @@"`
}

// rawPluginDecl: PLUGIN <name> <type> { fields... }
type rawPluginDecl struct {
	Pos        lexer.Position
	Name       string        `parser:"'PLUGIN' @(Ident | String)"`
	PluginType string        `parser:"@Ident"`
	Fields     []*FieldEntry `parser:"'{' @@* '}'"`
}

// rawPluginRef: <name> { fields... }? inside a route
type rawPluginRef struct {
	Pos    lexer.Position
	Name   string        `parser:"@(Ident | String)"`
	Fields []*FieldEntry `parser:"( '{' @@* '}' )?"`
}

// rawModelList: comma-separated model refs (trailing comma tolerated)
type rawModelList struct {
	Pos    lexer.Position
	Models []*rawModelRef `parser:"@@ ( ',' @@ )* ','?"`
}

// rawModelRef: "model_name" or model_name (options...)?
type rawModelRef struct {
	Pos     lexer.Position
	Model   string      `parser:"@(String | Ident)"`
	Options []*ModelOpt `parser:"( '(' @@ ( ',' @@ )* ','? ')' )?"`
}

// ModelOpt: key = value inside model options
type ModelOpt struct {
	Pos   lexer.Position
	Key   string `parser:"@Ident '='"`
	Value *Val   `parser:"@@"`
}

// rawAlgoSpec: <type> { fields... }?
type rawAlgoSpec struct {
	Pos      lexer.Position
	AlgoType string        `parser:"@Ident"`
	Fields   []*FieldEntry `parser:"( '{' @@* '}' )?"`
}

// ---------- Boolean Expressions (parsed by participle) ----------

// BoolExprTop: OR-separated terms
type BoolExprTop struct {
	Pos   lexer.Position
	Terms []*BoolAndTerm `parser:"@@ ( 'OR' @@ )*"`
}

// BoolAndTerm: AND-separated factors
type BoolAndTerm struct {
	Pos     lexer.Position
	Factors []*BoolFactor `parser:"@@ ( 'AND' @@ )*"`
}

// BoolFactor: NOT, parenthesized expr, or signal ref
type BoolFactor struct {
	Pos       lexer.Position
	Not       *BoolFactor       `parser:"  'NOT' @@"`
	Paren     *BoolExprTop      `parser:"| '(' @@ ')'"`
	SignalRef *rawSignalRefExpr `parser:"| @@"`
}

// rawSignalRefExpr: signal_type("signal_name", optional: fields)
type rawSignalRefExpr struct {
	Pos        lexer.Position
	SignalType string        `parser:"@Ident"`
	SignalName []lexer.Token `parser:"'(' @(String | Ident)"` // the name is the last one
	Fields     []*FieldEntry `parser:"@@* ')'"`
}

// ---------- Field / Value (parsed by participle) ----------

// FieldEntry: key: value ,?
type FieldEntry struct {
	Pos   lexer.Position
	Key   string `parser:"','? @Ident ':'"`
	Value *Val   `parser:"@@"`
}

// ObjectEntry represents a key-value entry inside a map literal, where keys
// may be bare identifiers or quoted strings.
type ObjectEntry struct {
	Pos   lexer.Position
	Key   string `parser:"','? @(Ident | String) ':'"`
	Value *Val   `parser:"@@"`
}

// Val: value union (string, int, float, bool, array, object, bare ident)
type Val struct {
	Pos      lexer.Position
	EndPos   lexer.Position
	Str      *string    `parser:"  @String"`
	Float    *float64   `parser:"| @Float"`
	Int      *int       `parser:"| @Int"`
	Bool     *string    `parser:"| @('true' | 'false')"`
	ArrayVal *ArrayVal  `parser:"| @@"`
	Object   *ObjectVal `parser:"| @@"`
	BareStr  *string    `parser:"| @Ident"`
}

// ObjectVal preserves the presence of an empty object independently of its fields.
type ObjectVal struct {
	Fields []*ObjectEntry `parser:"'{' @@* '}'"`
}

// ArrayVal wraps array parsing to handle empty arrays.
type ArrayVal struct {
	Pos   lexer.Position
	Items []*Val `parser:"'[' ( @@ ( ',' @@ )* ','? )? ']'"`
}

// ---------- Resolved AST (used by compiler/decompiler/validator) ----------

// Program is the root AST node, representing a complete DSL file.
type Program struct {
	SessionNamespace      string
	CandidateRequirements *config.CandidateRequirements
	ModelBindings         map[string]config.ModelBinding
	// RecipePlugins are ROUTING plugins: the plugins every decision of the
	// scope's recipe defaults to.
	RecipePlugins        []config.DecisionPlugin
	Strategy             string
	Entrypoints          []*EntrypointDecl
	Recipes              []*RecipeDecl
	Signals              []*SignalDecl
	ProjectionPartitions []*ProjectionPartitionDecl
	ProjectionScores     []*ProjectionScoreDecl
	ProjectionMappings   []*ProjectionMappingDecl
	Routes               []*RouteDecl
	Models               []*ModelDecl
	Plugins              []*PluginDecl
	TestBlocks           []*TestBlockDecl
}

// EntrypointTargetDecl is one weighted recipe target inside EntrypointDecl.
type EntrypointTargetDecl struct {
	Recipe string
	Weight int
}

// EntrypointDecl is the DSL form of one request-facing recipe binding.
// Default marks the entrypoint of the default recipe.
type EntrypointDecl struct {
	API         string
	ModelNames  []string
	Recipe      string
	Targets     []EntrypointTargetDecl
	Default     bool
	ClientAuth  *config.EntrypointClientAuth
	ReviewModel string
	MemoryModel string
	Pos         Position

	// AllowLossyTranslation is nil when the entrypoint takes the global
	// accepted losses.
	AllowLossyTranslation *[]string
	// ReasoningEffortPolicy is empty when the entrypoint takes the global
	// policy.
	ReasoningEffortPolicy string
}

// RecipeDecl is an isolated routing scope. Program contains only recipe-local
// signals, projections, plugins, decisions, and tests; models are resolved
// from the parent Program.
type RecipeDecl struct {
	Name        string
	Description string
	Program     *Program
	Pos         Position
}

// ProjectionPartitionDecl declares a mutually exclusive partition of signals.
// When Semantics is "softmax_exclusive", the runtime applies Voronoi
// normalization so that at most one member fires per query.
type ProjectionPartitionDecl struct {
	Name        string
	Semantics   string
	Temperature float64
	Members     []string
	Default     string
	Pos         Position

	rawFields []*FieldEntry
}

// ProjectionScoreDecl defines a weighted derived score over base signals.
type ProjectionScoreDecl struct {
	Name   string
	Method string
	Inputs []*ProjectionScoreInputDecl
	Pos    Position
}

// ProjectionScoreInputDecl is one weighted contribution to a projection score.
type ProjectionScoreInputDecl struct {
	SignalType  string
	SignalName  string
	Weight      float64
	ValueSource string
	Match       *float64
	Miss        float64

	nameToken sourceToken
}

// ProjectionMappingDecl maps one score into named routing outputs.
type ProjectionMappingDecl struct {
	Name        string
	Source      string
	Method      string
	Calibration *ProjectionMappingCalibrationDecl
	Outputs     []*ProjectionMappingOutputDecl
	Pos         Position
}

// ProjectionMappingCalibrationDecl controls confidence derived from the mapped band.
type ProjectionMappingCalibrationDecl struct {
	Method string
	Slope  float64
}

// ProjectionMappingOutputDecl defines one threshold band emitted by a mapping.
type ProjectionMappingOutputDecl struct {
	Name string
	LT   *float64
	LTE  *float64
	GT   *float64
	GTE  *float64
}

// TestBlockDecl declares expected routing outcomes for specific queries.
// Native validation paths can run them through the routing signal pipeline
// to catch conflicts that static checks cannot find.
type TestBlockDecl struct {
	Name    string
	Entries []*TestEntry
	Pos     Position
}

// TestEntry is a single query → expected route mapping inside a TEST block.
type TestEntry struct {
	Query     string
	RouteName string
	Pos       Position
}

// SignalDecl represents a SIGNAL declaration.
type SignalDecl struct {
	SignalType string
	Name       string
	Fields     map[string]Value
	Pos        Position

	// rawFields and end, the offset behind the closing brace, place quick fixes.
	rawFields []*FieldEntry
	end       int
}

// RouteDecl represents a ROUTE declaration.
type RouteDecl struct {
	Name                string
	Description         string
	OnUnknown           string
	Action              *ActionDecl
	Priority            int
	Tier                int
	When                BoolExpr
	Models              []*ModelRef
	Algorithm           *AlgoSpec
	Plugins             []*PluginRef
	CandidateIterations []*CandidateIterationDecl
	Retention           *RetentionDecl
	Output              *OutputDecl
	Pos                 Position

	priorityToken sourceToken
	tierToken     sourceToken
}

// OutputDecl is the resolved AST node for a route's OUTPUT block: the kinds
// its answers carry and its action, as written.
type OutputDecl struct {
	Kind   []string
	Action string
	// RawFields keep the parsed entries, so the validator and compiler report
	// an unknown or wrong-typed field instead of reading it as unset.
	RawFields []*FieldEntry
	Pos       Position
}

// ActionDecl is the resolved AST node for a route ACTION statement.
type ActionDecl struct {
	Type        string
	Destination string
	Pos         Position
}

// RetentionDecl is the resolved AST node for a route's RETENTION block.
// Pointer fields preserve tri-state semantics so we can tell "unset" apart
// from "explicitly false / 0".
type RetentionDecl struct {
	Drop                  *bool
	TTLTurns              *int
	KeepCurrentModel      *bool
	PreferPrefixRetention *bool
	Move                  string
	// RawFields preserves the parsed payload for validation. The typed fields
	// drop unknown or wrong-typed entries; the validator and compiler still
	// need the raw entries so authoring mistakes are reported instead of being
	// silently treated as an empty block.
	RawFields []*FieldEntry
	Pos       Position
}

// CandidateIterationDecl represents a bounded FOR ... IN block over candidate
// models. Source is either "decision.candidates" or "models".
type CandidateIterationDecl struct {
	Variable string
	Source   string
	Models   []*ModelRef
	Outputs  []*CandidateIterationOutputDecl
	Pos      Position
}

// CandidateIterationOutputDecl describes how the iteration feeds an existing
// routing construct. The initial output type is "model" with Value equal to the
// iteration variable.
type CandidateIterationOutputDecl struct {
	Type   string
	Value  string
	Models []*ModelRef
	Pos    Position
}

// ModelDecl represents a top-level model catalog entry.
type ModelDecl struct {
	Name   string
	Fields map[string]Value
	Pos    Position
}

// PluginDecl represents a top-level PLUGIN template declaration.
type PluginDecl struct {
	Name       string
	PluginType string
	Fields     map[string]Value
	Pos        Position
}

// PluginRef represents a plugin reference inside a ROUTE.
type PluginRef struct {
	Name   string
	Fields map[string]Value
	Pos    Position

	nameToken sourceToken
}

// ---------- Boolean Expressions (resolved) ----------

// BoolExpr is the interface for all boolean expression AST nodes.
type BoolExpr interface {
	boolExpr() // marker method
	GetPos() Position
}

// BoolAnd represents: <left> AND <right>
type BoolAnd struct {
	Left  BoolExpr
	Right BoolExpr
	Pos   Position
}

func (b *BoolAnd) boolExpr()        {}
func (b *BoolAnd) GetPos() Position { return b.Pos }

// BoolOr represents: <left> OR <right>
type BoolOr struct {
	Left  BoolExpr
	Right BoolExpr
	Pos   Position
}

func (b *BoolOr) boolExpr()        {}
func (b *BoolOr) GetPos() Position { return b.Pos }

// BoolNot represents: NOT <expr>
type BoolNot struct {
	Expr BoolExpr
	Pos  Position
}

func (b *BoolNot) boolExpr()        {}
func (b *BoolNot) GetPos() Position { return b.Pos }

// SignalRefExpr represents a signal reference in a boolean expression.
type SignalRefExpr struct {
	SignalType string
	SignalName string
	Fields     map[string]Value
	Pos        Position

	nameToken sourceToken
}

func (s *SignalRefExpr) boolExpr()        {}
func (s *SignalRefExpr) GetPos() Position { return s.Pos }

// ---------- Model References ----------

// ModelRef represents a model reference in a ROUTE.
type ModelRef struct {
	Model                string
	Reasoning            *bool
	Mode                 string
	Effort               string
	ReasoningDescription string
	LoRA                 string
	ParamSize            string
	Weight               float64
	// Rung is the model's place on the route's ladder (RETENTION move).
	Rung int
	Pos  Position

	nameToken sourceToken
	loraToken sourceToken
}

// ---------- Algorithm Specification ----------

// AlgoSpec represents an ALGORITHM block in a ROUTE.
type AlgoSpec struct {
	AlgoType string
	Fields   map[string]Value
	Pos      Position

	typeToken sourceToken
	rawFields []*FieldEntry
}

// ---------- Value Types ----------

// Value is the interface for all DSL value types.
type Value interface {
	value() // marker method
}

// StringValue represents a string literal.
type StringValue struct{ V string }

func (v StringValue) value() {}

// IntValue represents an integer literal.
type IntValue struct{ V int }

func (v IntValue) value() {}

// FloatValue represents a floating-point literal.
type FloatValue struct{ V float64 }

func (v FloatValue) value() {}

// BoolValue represents a boolean literal.
type BoolValue struct{ V bool }

func (v BoolValue) value() {}

// ArrayValue represents an array: [v1, v2, ...]
type ArrayValue struct{ Items []Value }

func (v ArrayValue) value() {}

// ObjectValue represents a nested object: { key: value, ... }
type ObjectValue struct{ Fields map[string]Value }

func (v ObjectValue) value() {}
