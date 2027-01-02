package dsl

import (
	"fmt"
	"regexp"
	"strconv"
	"strings"

	"github.com/alecthomas/participle/v2"
	"github.com/alecthomas/participle/v2/lexer"
)

const identifierPattern = `[a-zA-Z_][a-zA-Z0-9_\-\.\/]*`

var bareIdentifier = regexp.MustCompile("^" + identifierPattern + "$")

// dslLexer defines the lexical rules for the DSL.
var dslLexer = lexer.MustSimple([]lexer.SimpleRule{
	{Name: "Comment", Pattern: `#[^\n]*`},
	{Name: "Whitespace", Pattern: `[\s]+`},
	{Name: "Float", Pattern: `[+-]?[0-9]+\.[0-9]+`},
	{Name: "Int", Pattern: `[+-]?[0-9]+`},
	{Name: "String", Pattern: `"(?:[^"\\]|\\.)*"`},
	{Name: "Arrow", Pattern: `->|→`},
	{Name: "Ident", Pattern: identifierPattern},
	{Name: "LBrace", Pattern: `\{`},
	{Name: "RBrace", Pattern: `\}`},
	{Name: "LParen", Pattern: `\(`},
	{Name: "RParen", Pattern: `\)`},
	{Name: "LBracket", Pattern: `\[`},
	{Name: "RBracket", Pattern: `\]`},
	{Name: "Colon", Pattern: `:`},
	{Name: "Comma", Pattern: `,`},
	{Name: "GreaterThan", Pattern: `>`},
	{Name: "Equals", Pattern: `=`},
})

// rawParser is the participle parser for the DSL.
var rawParser = participle.MustBuild[rawProgram](
	participle.Lexer(dslLexer),
	participle.Elide("Comment", "Whitespace"),
	participle.UseLookahead(3),
)

// maxNestingDepth bounds parenthesis nesting before the participle parser
// runs. The grammar is recursive (BoolFactor -> BoolExprTop -> BoolFactor), so
// every level costs one stack frame; a 400 KB input with 200k levels ends in an
// unrecoverable "fatal error: stack overflow" that takes the whole process down.
// Real policies nest a handful of levels, so the cap stays far above legitimate
// input while keeping a request from deciding how much stack to burn.
const maxNestingDepth = 256

// exceedsNestingDepth reports whether parentheses nest deeper than limit.
// String literals and comments are skipped so their contents cannot trip it.
func exceedsNestingDepth(input string, limit int) bool {
	depth := 0
	for i := 0; i < len(input); i++ {
		switch input[i] {
		case '"':
			for i++; i < len(input) && input[i] != '"'; i++ {
				if input[i] == '\\' {
					i++
				}
			}
		case '#':
			for i < len(input) && input[i] != '\n' {
				i++
			}
		case '(':
			depth++
			if depth > limit {
				return true
			}
		case ')':
			if depth > 0 {
				depth--
			}
		}
	}
	return false
}

// Parse tokenizes and parses a DSL source string into a Program AST.
// If the input has syntax errors, Parse attempts error recovery by
// splitting the input into top-level blocks and parsing each independently.
func Parse(input string) (*Program, []error) {
	if exceedsNestingDepth(input, maxNestingDepth) {
		return nil, []error{fmt.Errorf("dsl: parentheses nest deeper than %d levels", maxNestingDepth)}
	}

	raw, err := rawParser.ParseString("", input)
	if err == nil {
		return rawToProgram(raw)
	}

	// Error recovery: split input into top-level blocks and parse each
	blocks := splitTopLevelBlocks(input)
	if len(blocks) <= 1 {
		return nil, []error{err}
	}

	prog := &Program{}
	var allErrors []error
	parsedAny := false
	// Each block is parsed on its own, so pad it with the blank lines that
	// precede it: a position participle reports is then the file's line.
	cursor := 0
	for _, block := range blocks {
		trimmed := strings.TrimSpace(block)
		if trimmed == "" {
			cursor += len(block)
			continue
		}
		start := strings.Index(input[cursor:], trimmed)
		if start < 0 {
			start = 0
		}
		start += cursor
		padding := strings.Count(input[:start], "\n")
		cursor = start + len(trimmed)
		r, e := parseBlock(strings.Repeat("\n", padding)+trimmed, start-padding)
		if e != nil {
			allErrors = append(allErrors, e)
			continue
		}
		parsedAny = true
		resolved, lowerErrs := rawToProgram(r)
		mergeProgram(prog, resolved)
		allErrors = append(allErrors, lowerErrs...)
	}

	if !parsedAny {
		return nil, []error{err}
	}
	return prog, allErrors
}

// parseBlock parses one block of a larger input. Its tokens get the offset they
// have in that input: shift bytes more than in the block.
func parseBlock(block string, shift int) (*rawProgram, error) {
	tokens, err := dslLexer.LexString("", block)
	if err != nil {
		return nil, err
	}
	symbols := dslLexer.Symbols()
	peeking, err := lexer.Upgrade(shiftedLexer{tokens, shift}, symbols["Comment"], symbols["Whitespace"])
	if err != nil {
		return nil, err
	}
	return rawParser.ParseFromLexer(peeking)
}

type shiftedLexer struct {
	lexer.Lexer
	shift int
}

func (l shiftedLexer) Next() (lexer.Token, error) {
	token, err := l.Lexer.Next()
	token.Pos.Offset += l.shift
	return token, err
}

// lastToken is the last token of a statement: its value, when it has only one.
func lastToken(tokens []lexer.Token) sourceToken {
	if len(tokens) == 0 {
		return sourceToken{}
	}
	last := tokens[len(tokens)-1]
	return tokenAt(last.Pos, last.Value)
}

// splitTopLevelBlocks splits DSL source into top-level blocks by finding
// top-level keywords (SIGNAL, ROUTE, MODEL, PLUGIN) that appear outside of
// braces.
func splitTopLevelBlocks(input string) []string {
	var blocks []string
	depth := 0
	start := 0
	keywords := []string{
		"DECISION_TREE", "ENTRYPOINT", "PROJECTION", "ROUTING", "RECIPE",
		"SIGNAL", "ROUTE", "MODEL", "PLUGIN", "TEST",
	}

	for i := 0; i < len(input); i++ {
		ch := input[i]
		if ch == '"' {
			// skip string literals
			i++
			for i < len(input) && input[i] != '"' {
				if input[i] == '\\' {
					i++
				}
				i++
			}
			continue
		}
		if ch == '#' {
			// skip comments
			for i < len(input) && input[i] != '\n' {
				i++
			}
			continue
		}
		if ch == '{' {
			depth++
			continue
		}
		if ch == '}' {
			depth--
			continue
		}
		if depth == 0 {
			for _, kw := range keywords {
				if i+len(kw) <= len(input) && input[i:i+len(kw)] == kw {
					// Check that it's at a word boundary
					if i > 0 && isIdentPart(rune(input[i-1])) {
						continue
					}
					if i+len(kw) < len(input) && isIdentPart(rune(input[i+len(kw)])) {
						continue
					}
					// Found a top-level keyword — split here
					if i > start {
						blocks = append(blocks, input[start:i])
					}
					start = i
					break
				}
			}
		}
	}
	if start < len(input) {
		blocks = append(blocks, input[start:])
	}
	return blocks
}

// ---------- Raw → Resolved Conversion ----------

// optionShape says whether a modifier's value has the shape its key is read
// in: the compiler reads a model's reasoning as true/false, its text options
// as quoted strings, and its numbers as numbers. A value of any other shape is
// a typo, and silently dropping it would let Format delete it.
func optionShape(v *Val, key string) bool {
	if v == nil {
		return false
	}
	switch key {
	case "reasoning":
		return v.Bool != nil
	case "effort", "mode", "reasoning_description", "lora", "param_size":
		return v.Str != nil
	case "weight":
		return v.Int != nil || v.Float != nil
	case "rung":
		return v.Int != nil
	}
	return false
}

var routeOptionKeys = map[string]bool{"description": true, "on_unknown": true}

var modelOptionKeys = map[string]bool{
	"reasoning": true, "effort": true, "mode": true, "reasoning_description": true,
	"lora": true, "param_size": true, "weight": true, "rung": true,
}

// optionErrors reports a modifier whose key is not read or whose value cannot
// be read, instead of letting rawToRoute and rawToModelRef drop it silently.
func optionErrors(route *rawRouteDecl) []error {
	var errs []error
	for _, opt := range route.Opts {
		switch {
		case !routeOptionKeys[opt.Key]:
			errs = append(errs, fmt.Errorf("%s: unknown route option %q", opt.Pos, opt.Key))
		case opt.Value == nil || opt.Value.Str == nil:
			errs = append(errs, fmt.Errorf("%s: route option %q expects a quoted string", opt.Pos, opt.Key))
		}
	}
	for _, item := range route.Body {
		errs = append(errs, modelOptionErrors(item.Model)...)
		errs = append(errs, candidateIterationOptionErrors(item.CandidateFor)...)
	}
	return errs
}

// candidateIterationOptionErrors validates MODEL references before conversion,
// both in the explicit source list and in the iteration's MODEL outputs.
func candidateIterationOptionErrors(iter *rawCandidateForDecl) []error {
	if iter == nil {
		return nil
	}
	var errs []error
	if iter.Source != nil {
		errs = append(errs, modelOptionErrors(iter.Source.Models)...)
	}
	for _, item := range iter.Body {
		errs = append(errs, modelOptionErrors(item.Model)...)
	}
	return errs
}

// modelOptionErrors applies the same MODEL option contract wherever references appear.
func modelOptionErrors(models *rawModelList) []error {
	if models == nil {
		return nil
	}
	var errs []error
	for _, ref := range models.Models {
		name := unquote(ref.Model)
		for _, opt := range ref.Options {
			switch {
			case !modelOptionKeys[opt.Key]:
				errs = append(errs, fmt.Errorf("%s: unknown model option %q for %q", opt.Pos, opt.Key, name))
			case !optionShape(opt.Value, opt.Key):
				errs = append(errs, fmt.Errorf("%s: model option %q for %q cannot be read from this value", opt.Pos, opt.Key, name))
			}
		}
	}
	return errs
}

func rawToProgram(raw *rawProgram) (*Program, []error) {
	prog := &Program{}
	var errs []error
	hasDirectRoutes := false
	treeCount := 0
	for _, entry := range raw.Entries {
		switch {
		case entry.Routing != nil:
			errs = append(errs, applyRawRouting(prog, entry.Routing)...)
		case entry.Entrypoint != nil:
			decl, entryErrs := rawToEntrypoint(entry.Entrypoint)
			prog.Entrypoints = append(prog.Entrypoints, decl)
			errs = append(errs, entryErrs...)
		case entry.Recipe != nil:
			decl, recipeErrs := rawToRecipe(entry.Recipe)
			prog.Recipes = append(prog.Recipes, decl)
			errs = append(errs, recipeErrs...)
		case entry.Signal != nil:
			prog.Signals = append(prog.Signals, rawToSignal(entry.Signal))
		case entry.Projection != nil:
			switch entry.Projection.Kind {
			case "partition":
				prog.ProjectionPartitions = append(prog.ProjectionPartitions, rawToProjectionPartition(entry.Projection))
			case "score":
				prog.ProjectionScores = append(prog.ProjectionScores, rawToProjectionScore(entry.Projection))
			case "mapping":
				prog.ProjectionMappings = append(prog.ProjectionMappings, rawToProjectionMapping(entry.Projection))
			}
		case entry.Route != nil:
			hasDirectRoutes = true
			errs = append(errs, optionErrors(entry.Route)...)
			prog.Routes = append(prog.Routes, rawToRoute(entry.Route))
		case entry.DecisionTree != nil:
			treeCount++
			routes, treeErrs := rawDecisionTreeToRoutes(entry.DecisionTree, treeCount-1)
			prog.Routes = append(prog.Routes, routes...)
			errs = append(errs, treeErrs...)
		case entry.Model != nil:
			prog.Models = append(prog.Models, rawToModelDecl(entry.Model))
		case entry.Plugin != nil:
			prog.Plugins = append(prog.Plugins, rawToPlugin(entry.Plugin))
		case entry.TestBlock != nil:
			prog.TestBlocks = append(prog.TestBlocks, rawToTestBlock(entry.TestBlock))
		}
	}
	if hasDirectRoutes && treeCount > 0 {
		errs = append(errs, fmt.Errorf("DECISION_TREE and ROUTE declarations cannot coexist in the same program. Use only DECISION_TREE (for if/else conditional logic) or only ROUTE (for priority-based routing with WHEN clauses), not both"))
	}
	return prog, errs
}

func mergeProgram(dst, src *Program) {
	if src.ModelBindings != nil {
		if dst.ModelBindings == nil {
			dst.ModelBindings = cloneModelBindings(src.ModelBindings)
		} else {
			for name, binding := range src.ModelBindings {
				dst.ModelBindings[name] = binding
			}
		}
	}
	if src.CandidateRequirements != nil {
		dst.CandidateRequirements = src.CandidateRequirements.Clone()
	}
	if src.SessionNamespace != "" {
		dst.SessionNamespace = src.SessionNamespace
	}
	if src.Strategy != "" {
		dst.Strategy = src.Strategy
	}
	dst.Entrypoints = append(dst.Entrypoints, src.Entrypoints...)
	dst.Recipes = append(dst.Recipes, src.Recipes...)
	dst.Signals = append(dst.Signals, src.Signals...)
	dst.ProjectionPartitions = append(dst.ProjectionPartitions, src.ProjectionPartitions...)
	dst.ProjectionScores = append(dst.ProjectionScores, src.ProjectionScores...)
	dst.ProjectionMappings = append(dst.ProjectionMappings, src.ProjectionMappings...)
	dst.Routes = append(dst.Routes, src.Routes...)
	dst.Models = append(dst.Models, src.Models...)
	dst.Plugins = append(dst.Plugins, src.Plugins...)
	dst.TestBlocks = append(dst.TestBlocks, src.TestBlocks...)
}

func rawToProjectionPartition(r *rawProjectionDecl) *ProjectionPartitionDecl {
	partition := &ProjectionPartitionDecl{
		Name:      unquoteIdent(r.Name),
		Pos:       posFromLexer(r.Pos),
		rawFields: r.Fields,
	}
	fields := entriesToMap(r.Fields)
	if v, ok := fields["semantics"]; ok {
		if sv, ok := v.(StringValue); ok {
			partition.Semantics = sv.V
		}
	}
	if v, ok := fields["temperature"]; ok {
		switch tv := v.(type) {
		case FloatValue:
			partition.Temperature = tv.V
		case IntValue:
			partition.Temperature = float64(tv.V)
		}
	}
	if v, ok := fields["members"]; ok {
		if av, ok := v.(ArrayValue); ok {
			for _, item := range av.Items {
				if sv, ok := item.(StringValue); ok {
					partition.Members = append(partition.Members, sv.V)
				}
			}
		}
	}
	if v, ok := fields["default"]; ok {
		if sv, ok := v.(StringValue); ok {
			partition.Default = sv.V
		}
	}
	return partition
}

func rawToProjectionScore(r *rawProjectionDecl) *ProjectionScoreDecl {
	score := &ProjectionScoreDecl{
		Name:   unquoteIdent(r.Name),
		Pos:    posFromLexer(r.Pos),
		Method: "weighted_sum",
	}
	fields := entriesToMap(r.Fields)
	if method, ok := getStringField(fields, "method"); ok {
		score.Method = method
	}
	if rawInputs, ok := fields["inputs"].(ArrayValue); ok {
		written := fieldValues(r.Fields)["inputs"]
		for i, item := range rawInputs.Items {
			ov, ok := item.(ObjectValue)
			if !ok {
				continue
			}
			input := &ProjectionScoreInputDecl{
				nameToken: stringToken(written.item(i).objectValues()["name"]),
			}
			if signalType, ok := getStringField(ov.Fields, "type"); ok {
				input.SignalType = signalType
			}
			if signalName, ok := getStringField(ov.Fields, "name"); ok {
				input.SignalName = signalName
			}
			if weight, ok := getFloat64Field(ov.Fields, "weight"); ok {
				input.Weight = weight
			}
			if valueSource, ok := getStringField(ov.Fields, "value_source"); ok {
				input.ValueSource = valueSource
			}
			if match, ok := getFloat64Field(ov.Fields, "match"); ok {
				input.Match = &match
			}
			if miss, ok := getFloat64Field(ov.Fields, "miss"); ok {
				input.Miss = miss
			}
			score.Inputs = append(score.Inputs, input)
		}
	}
	return score
}

func rawToProjectionMapping(r *rawProjectionDecl) *ProjectionMappingDecl {
	mapping := &ProjectionMappingDecl{
		Name:   unquoteIdent(r.Name),
		Pos:    posFromLexer(r.Pos),
		Method: "threshold_bands",
	}
	fields := entriesToMap(r.Fields)
	if source, ok := getStringField(fields, "source"); ok {
		mapping.Source = source
	}
	if method, ok := getStringField(fields, "method"); ok {
		mapping.Method = method
	}
	if calibrationObj, ok := fields["calibration"].(ObjectValue); ok {
		calibration := &ProjectionMappingCalibrationDecl{}
		if method, ok := getStringField(calibrationObj.Fields, "method"); ok {
			calibration.Method = method
		}
		if slope, ok := getFloat64Field(calibrationObj.Fields, "slope"); ok {
			calibration.Slope = slope
		}
		mapping.Calibration = calibration
	}
	if rawOutputs, ok := fields["outputs"].(ArrayValue); ok {
		for _, item := range rawOutputs.Items {
			ov, ok := item.(ObjectValue)
			if !ok {
				continue
			}
			output := &ProjectionMappingOutputDecl{}
			if name, ok := getStringField(ov.Fields, "name"); ok {
				output.Name = name
			}
			if v, ok := getFloat64Field(ov.Fields, "lt"); ok {
				output.LT = float64Ptr(v)
			}
			if v, ok := getFloat64Field(ov.Fields, "lte"); ok {
				output.LTE = float64Ptr(v)
			}
			if v, ok := getFloat64Field(ov.Fields, "gt"); ok {
				output.GT = float64Ptr(v)
			}
			if v, ok := getFloat64Field(ov.Fields, "gte"); ok {
				output.GTE = float64Ptr(v)
			}
			mapping.Outputs = append(mapping.Outputs, output)
		}
	}
	return mapping
}

func float64Ptr(v float64) *float64 {
	return &v
}

func rawToTestBlock(r *rawTestBlockDecl) *TestBlockDecl {
	tb := &TestBlockDecl{
		Name: unquoteIdent(r.Name),
		Pos:  posFromLexer(r.Pos),
	}
	for _, entry := range r.Entries {
		tb.Entries = append(tb.Entries, &TestEntry{
			Query:     unquote(entry.Query),
			RouteName: unquoteIdent(entry.RouteName),
			Pos:       posFromLexer(entry.Pos),
		})
	}
	return tb
}

func rawToSignal(r *rawSignalDecl) *SignalDecl {
	return &SignalDecl{
		SignalType: r.SignalType,
		Name:       unquoteIdent(r.Name),
		Fields:     entriesToMap(r.Fields),
		Pos:        posFromLexer(r.Pos),
		rawFields:  r.Fields,
		end:        r.EndPos.Offset,
	}
}

func rawToRoute(r *rawRouteDecl) *RouteDecl {
	route := &RouteDecl{
		Name: unquoteIdent(r.Name),
		Pos:  posFromLexer(r.Pos),
	}

	applyRouteOptions(route, r.Opts)

	// Process body items
	for _, item := range r.Body {
		switch {
		case item.Priority != nil:
			route.Priority, route.priorityToken = *item.Priority, lastToken(item.Tokens)
		case item.Tier != nil:
			route.Tier, route.tierToken = *item.Tier, lastToken(item.Tokens)
		case item.When != nil:
			route.When = toBoolExpr(item.When)
		case item.Model != nil:
			for _, m := range item.Model.Models {
				route.Models = append(route.Models, rawToModelRef(m))
			}
		case item.Algorithm != nil:
			route.Algorithm = rawToAlgo(item.Algorithm)
		case item.Plugin != nil:
			route.Plugins = append(route.Plugins, rawToPluginRef(item.Plugin))
		case item.Description != nil:
			route.Description = unquote(*item.Description)
		case item.Action != nil:
			route.Action = &ActionDecl{
				Type:        item.Action.Type,
				Destination: unquoteIdent(item.Action.Destination),
				Pos:         posFromLexer(item.Action.Pos),
			}
		case item.CandidateFor != nil:
			route.CandidateIterations = append(route.CandidateIterations, rawToCandidateIteration(item.CandidateFor))
		case item.Retention != nil:
			route.Retention = rawToRetentionDecl(item.Retention)
		case item.Output != nil:
			route.Output = rawToOutputDecl(item.Output)
		}
	}

	return route
}

func rawToModelDecl(r *rawModelDecl) *ModelDecl {
	return &ModelDecl{
		Name:   unquoteIdent(r.Name),
		Fields: entriesToMap(r.Fields),
		Pos:    posFromLexer(r.Pos),
	}
}

func rawToPlugin(r *rawPluginDecl) *PluginDecl {
	return &PluginDecl{
		Name:       unquoteIdent(r.Name),
		PluginType: normalizePluginName(r.PluginType),
		Fields:     entriesToMap(r.Fields),
		Pos:        posFromLexer(r.Pos),
	}
}

func rawToPluginRef(r *rawPluginRef) *PluginRef {
	ref := &PluginRef{
		Name:      normalizePluginName(unquoteIdent(r.Name)),
		Pos:       posFromLexer(r.Pos),
		nameToken: tokenAt(r.Pos, r.Name),
	}
	if len(r.Fields) > 0 {
		ref.Fields = entriesToMap(r.Fields)
	}
	return ref
}

// knownInlinePluginAliases maps hyphenated plugin type names to their canonical
// underscore form. Only known inline types are normalized; template names pass
// through unchanged so "PLUGIN my-template system_prompt {}" keeps its name.
var knownInlinePluginAliases = map[string]string{
	"response-cache":  "response_cache",
	"system-prompt":   "system_prompt",
	"header-mutation": "header_mutation",
	"router-replay":   "router_replay",
	"fast-response":   "fast_response",
	"request-params":  "request_params",
}

// normalizePluginName converts known hyphenated plugin type aliases to their
// canonical underscore form. Unknown names (e.g. template references) are
// returned unchanged.
func normalizePluginName(name string) string {
	if canonical, ok := knownInlinePluginAliases[name]; ok {
		return canonical
	}
	return name
}

func rawToAlgo(r *rawAlgoSpec) *AlgoSpec {
	return &AlgoSpec{
		AlgoType:  r.AlgoType,
		Fields:    entriesToMap(r.Fields),
		Pos:       posFromLexer(r.Pos),
		typeToken: tokenAt(r.Pos, r.AlgoType),
		rawFields: r.Fields,
	}
}

func rawToModelRef(r *rawModelRef) *ModelRef {
	m := &ModelRef{
		Model:     unquote(r.Model),
		Pos:       posFromLexer(r.Pos),
		nameToken: tokenAt(r.Pos, r.Model),
	}
	for _, opt := range r.Options {
		if opt.Value == nil {
			continue
		}
		v := opt.Value
		switch opt.Key {
		case "reasoning":
			if v.Bool != nil {
				b := *v.Bool == "true"
				m.Reasoning = &b
			}
		case "effort":
			if v.Str != nil {
				m.Effort = unquote(*v.Str)
			}
		case "mode":
			if v.Str != nil {
				m.Mode = unquote(*v.Str)
			}
		case "reasoning_description":
			if v.Str != nil {
				m.ReasoningDescription = unquote(*v.Str)
			}
		case "lora":
			if v.Str != nil {
				m.LoRA, m.loraToken = unquote(*v.Str), stringToken(v)
			}
		case "param_size":
			if v.Str != nil {
				m.ParamSize = unquote(*v.Str)
			}
		case "weight":
			if v.Int != nil {
				m.Weight = float64(*v.Int)
			} else if v.Float != nil {
				m.Weight = *v.Float
			}
		case "rung":
			if v.Int != nil {
				m.Rung = *v.Int
			}
		}
	}
	return m
}

// ---------- Boolean Expression Conversion ----------

func toBoolExpr(top *BoolExprTop) BoolExpr {
	if top == nil || len(top.Terms) == 0 {
		return nil
	}
	result := toAndExpr(top.Terms[0])
	for i := 1; i < len(top.Terms); i++ {
		right := toAndExpr(top.Terms[i])
		result = &BoolOr{Left: result, Right: right, Pos: posFromLexer(top.Pos)}
	}
	return result
}

func toAndExpr(term *BoolAndTerm) BoolExpr {
	if term == nil || len(term.Factors) == 0 {
		return nil
	}
	result := toFactorExpr(term.Factors[0])
	for i := 1; i < len(term.Factors); i++ {
		right := toFactorExpr(term.Factors[i])
		result = &BoolAnd{Left: result, Right: right, Pos: posFromLexer(term.Pos)}
	}
	return result
}

func toFactorExpr(f *BoolFactor) BoolExpr {
	if f == nil {
		return nil
	}
	pos := posFromLexer(f.Pos)
	switch {
	case f.Not != nil:
		return &BoolNot{Expr: toFactorExpr(f.Not), Pos: pos}
	case f.Paren != nil:
		return toBoolExpr(f.Paren)
	case f.SignalRef != nil:
		name := lastToken(f.SignalRef.SignalName)
		return &SignalRefExpr{
			SignalType: f.SignalRef.SignalType,
			SignalName: unquote(name.raw),
			Fields:     entriesToMap(f.SignalRef.Fields),
			Pos:        pos,
			nameToken:  name,
		}
	}
	return nil
}

// ---------- Field / Value Conversion ----------

func entriesToMap(entries []*FieldEntry) map[string]Value {
	result := make(map[string]Value, len(entries))
	for _, e := range entries {
		if e != nil && e.Value != nil {
			result[e.Key] = valToValue(e.Value)
		}
	}
	return result
}

func objectEntriesToMap(entries []*ObjectEntry) map[string]Value {
	result := make(map[string]Value, len(entries))
	for _, e := range entries {
		if e != nil && e.Value != nil {
			result[unquoteIdent(e.Key)] = valToValue(e.Value)
		}
	}
	return result
}

func valToValue(v *Val) Value {
	if v == nil {
		return nil
	}
	switch {
	case v.Str != nil:
		return StringValue{V: unquote(*v.Str)}
	case v.Float != nil:
		return FloatValue{V: *v.Float}
	case v.Int != nil:
		return IntValue{V: *v.Int}
	case v.Bool != nil:
		return BoolValue{V: *v.Bool == "true"}
	case v.ArrayVal != nil:
		items := make([]Value, 0, len(v.ArrayVal.Items))
		for _, item := range v.ArrayVal.Items {
			items = append(items, valToValue(item))
		}
		return ArrayValue{Items: items}
	case v.Object != nil:
		return ObjectValue{Fields: objectEntriesToMap(v.Object.Fields)}
	case v.BareStr != nil:
		return StringValue{V: *v.BareStr}
	}
	return nil
}

// ---------- String Helpers ----------

// unquote removes surrounding quotes and handles escapes.
func unquote(s string) string {
	if len(s) >= 2 && s[0] == '"' && s[len(s)-1] == '"' {
		if unq, err := strconv.Unquote(s); err == nil {
			return unq
		}
		return s[1 : len(s)-1]
	}
	return s
}

// unquoteIdent unquotes a name that may be either a bare ident or a quoted string.
func unquoteIdent(s string) string {
	return unquote(s)
}

// ---------- Legacy Token/Lex Compatibility ----------

// TokenType represents the type of a lexical token.
type TokenType int

const (
	TOKEN_EOF TokenType = iota
	TOKEN_ILLEGAL
	TOKEN_IDENT
	TOKEN_STRING
	TOKEN_INT
	TOKEN_FLOAT
	TOKEN_BOOL
	TOKEN_COMMENT
	TOKEN_SIGNAL
	TOKEN_ROUTE
	TOKEN_PLUGIN
	TOKEN_PRIORITY
	TOKEN_WHEN
	TOKEN_MODEL
	TOKEN_ALGORITHM
	TOKEN_FOR
	TOKEN_IN
	TOKEN_AND
	TOKEN_OR
	TOKEN_NOT
	TOKEN_LBRACE
	TOKEN_RBRACE
	TOKEN_LPAREN
	TOKEN_RPAREN
	TOKEN_LBRACKET
	TOKEN_RBRACKET
	TOKEN_COLON
	TOKEN_COMMA
	TOKEN_EQUALS
)

func (t TokenType) String() string {
	names := map[TokenType]string{
		TOKEN_EOF: "EOF", TOKEN_ILLEGAL: "ILLEGAL", TOKEN_IDENT: "IDENT",
		TOKEN_STRING: "STRING", TOKEN_INT: "INT", TOKEN_FLOAT: "FLOAT",
		TOKEN_BOOL: "BOOL", TOKEN_COMMENT: "COMMENT", TOKEN_SIGNAL: "SIGNAL",
		TOKEN_ROUTE: "ROUTE", TOKEN_PLUGIN: "PLUGIN", TOKEN_PRIORITY: "PRIORITY",
		TOKEN_WHEN: "WHEN", TOKEN_MODEL: "MODEL", TOKEN_ALGORITHM: "ALGORITHM",
		TOKEN_FOR: "FOR", TOKEN_IN: "IN", TOKEN_AND: "AND", TOKEN_OR: "OR", TOKEN_NOT: "NOT",
		TOKEN_LBRACE: "{", TOKEN_RBRACE: "}",
		TOKEN_LPAREN: "(", TOKEN_RPAREN: ")", TOKEN_LBRACKET: "[",
		TOKEN_RBRACKET: "]", TOKEN_COLON: ":", TOKEN_COMMA: ",", TOKEN_EQUALS: "=",
	}
	if s, ok := names[t]; ok {
		return s
	}
	return fmt.Sprintf("TokenType(%d)", t)
}

// Token represents a single lexical token.
type Token struct {
	Type    TokenType
	Literal string
	Pos     Position
}

func (t Token) String() string {
	return fmt.Sprintf("Token(%s, %q, %s)", t.Type, t.Literal, t.Pos)
}

// Lex tokenizes the DSL source (backward compatibility for validator).
func Lex(input string) ([]Token, []error) {
	lex, err := dslLexer.Lex("", strings.NewReader(input))
	if err != nil {
		return nil, []error{err}
	}

	keywordMap := map[string]TokenType{
		"SIGNAL": TOKEN_SIGNAL, "ROUTE": TOKEN_ROUTE,
		"PLUGIN": TOKEN_PLUGIN, "TEST": TOKEN_IDENT,
		"PRIORITY": TOKEN_PRIORITY, "TIER": TOKEN_IDENT, "WHEN": TOKEN_WHEN,
		"MODEL": TOKEN_MODEL, "ALGORITHM": TOKEN_ALGORITHM,
		"FOR": TOKEN_FOR, "IN": TOKEN_IN,
		"AND": TOKEN_AND, "OR": TOKEN_OR, "NOT": TOKEN_NOT,
		"true": TOKEN_BOOL, "false": TOKEN_BOOL,
	}
	punctMap := map[lexer.TokenType]TokenType{}

	symMap := dslLexer.Symbols()
	identSym := symMap["Ident"]
	stringSym := symMap["String"]
	intSym := symMap["Int"]
	floatSym := symMap["Float"]
	eofSym := symMap["EOF"]
	lbraceSym := symMap["LBrace"]
	rbraceSym := symMap["RBrace"]
	lparenSym := symMap["LParen"]
	rparenSym := symMap["RParen"]
	lbracketSym := symMap["LBracket"]
	rbracketSym := symMap["RBracket"]
	colonSym := symMap["Colon"]
	commaSym := symMap["Comma"]
	equalsSym := symMap["Equals"]
	arrowSym := symMap["Arrow"]
	greaterThanSym := symMap["GreaterThan"]
	commentSym := symMap["Comment"]
	wsSym := symMap["Whitespace"]

	punctMap[lbraceSym] = TOKEN_LBRACE
	punctMap[rbraceSym] = TOKEN_RBRACE
	punctMap[lparenSym] = TOKEN_LPAREN
	punctMap[rparenSym] = TOKEN_RPAREN
	punctMap[lbracketSym] = TOKEN_LBRACKET
	punctMap[rbracketSym] = TOKEN_RBRACKET
	punctMap[colonSym] = TOKEN_COLON
	punctMap[commaSym] = TOKEN_COMMA
	punctMap[equalsSym] = TOKEN_EQUALS
	_ = arrowSym
	_ = greaterThanSym

	var tokens []Token
	for {
		t, err := lex.Next()
		if err != nil {
			return nil, []error{err}
		}

		pos := Position{Line: t.Pos.Line, Column: t.Pos.Column}

		switch t.Type {
		case eofSym:
			tokens = append(tokens, Token{Type: TOKEN_EOF, Literal: "", Pos: pos})
			return tokens, nil
		case wsSym, commentSym:
			continue
		case identSym:
			if kwType, ok := keywordMap[t.Value]; ok {
				tokens = append(tokens, Token{Type: kwType, Literal: t.Value, Pos: pos})
			} else {
				tokens = append(tokens, Token{Type: TOKEN_IDENT, Literal: t.Value, Pos: pos})
			}
		case stringSym:
			tokens = append(tokens, Token{Type: TOKEN_STRING, Literal: unquote(t.Value), Pos: pos})
		case intSym:
			tokens = append(tokens, Token{Type: TOKEN_INT, Literal: t.Value, Pos: pos})
		case floatSym:
			tokens = append(tokens, Token{Type: TOKEN_FLOAT, Literal: t.Value, Pos: pos})
		default:
			if pType, ok := punctMap[t.Type]; ok {
				tokens = append(tokens, Token{Type: pType, Literal: t.Value, Pos: pos})
			}
		}
	}
}

// LookupIdent returns the token type for an identifier string.
func LookupIdent(ident string) TokenType {
	keywords := map[string]TokenType{
		"SIGNAL": TOKEN_SIGNAL, "ROUTE": TOKEN_ROUTE,
		"PLUGIN": TOKEN_PLUGIN, "TEST": TOKEN_IDENT,
		"PRIORITY": TOKEN_PRIORITY, "TIER": TOKEN_IDENT, "WHEN": TOKEN_WHEN,
		"MODEL": TOKEN_MODEL, "ALGORITHM": TOKEN_ALGORITHM,
		"FOR": TOKEN_FOR, "IN": TOKEN_IN,
		"AND": TOKEN_AND, "OR": TOKEN_OR, "NOT": TOKEN_NOT,
		"true": TOKEN_BOOL, "false": TOKEN_BOOL,
	}
	if tok, ok := keywords[ident]; ok {
		return tok
	}
	return TOKEN_IDENT
}

// isIdentPart reports whether ch is allowed after the first character of a DSL identifier.
func isIdentPart(ch rune) bool {
	return (ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') ||
		(ch >= '0' && ch <= '9') || ch == '_' || ch == '-' || ch == '.' || ch == '/'
}
