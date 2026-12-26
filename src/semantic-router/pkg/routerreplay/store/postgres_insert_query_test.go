package store

import (
	"encoding/json"
	"regexp"
	"strings"
	"testing"
	"time"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/projectiontrace"
)

// TestPostgresInsertQueryColumnArgsAlignment pins the three-way invariant
// between the INSERT column list, the $N placeholder list, and the slice
// returned by postgresInsertRecord.args().
//
// Background: PR #1857 added projection_trace to the column list but forgot
// to add $51 to the VALUES clause. Postgres rejected every write with
// "INSERT has more target columns than expressions"; the error was swallowed
// by persistReplayRecord and the dashboard Insight panel silently stayed
// empty for 25 days before anyone noticed.
func TestPostgresInsertQueryColumnArgsAlignment(t *testing.T) {
	cols := extractInsertColumns(t, postgresInsertQueryTemplate)
	if len(cols) == 0 {
		t.Fatalf("could not extract column list from postgresInsertQueryTemplate")
	}

	placeholders := extractInsertPlaceholders(t, postgresInsertQueryTemplate)
	if len(placeholders) == 0 {
		t.Fatalf("could not extract placeholder list from postgresInsertQueryTemplate")
	}

	args := samplePostgresInsertArgs(t)

	if len(cols) != len(placeholders) {
		t.Errorf("column / placeholder count mismatch: %d columns vs %d placeholders\ncolumns=%v\nplaceholders=%v",
			len(cols), len(placeholders), cols, placeholders)
	}
	if len(cols) != len(args) {
		t.Errorf("column / args count mismatch: %d columns vs %d args from postgresInsertRecord.args()",
			len(cols), len(args))
	}
	if len(placeholders) != len(args) {
		t.Errorf("placeholder / args count mismatch: %d placeholders vs %d args", len(placeholders), len(args))
	}

	for i, p := range placeholders {
		want := "$" + itoa(i+1)
		if p != want {
			t.Errorf("placeholder #%d is %q, expected %q (placeholders must be sequential $1..$N)", i+1, p, want)
		}
	}
}

// TestPostgresInsertSelectColumnAlignment pins the write path against the read
// path. postgresRecordRow.scanDestinations() is positional, so it only decodes
// correctly while postgresRecordSelectColumns lists the same columns in the same
// order as the INSERT statement. A column added to one list but not the other
// round trips as a zero value instead of failing loudly.
func TestPostgresInsertSelectColumnAlignment(t *testing.T) {
	insertCols := extractInsertColumns(t, postgresInsertQueryTemplate)
	selectCols := splitColumnList(postgresRecordSelectColumns)

	if len(insertCols) != len(selectCols) {
		t.Fatalf("insert / select column count mismatch: %d vs %d\ninsert=%v\nselect=%v",
			len(insertCols), len(selectCols), insertCols, selectCols)
	}
	for i := range insertCols {
		if insertCols[i] != selectCols[i] {
			t.Errorf("column #%d differs: insert=%q select=%q", i+1, insertCols[i], selectCols[i])
		}
	}

	row := postgresRecordRow{}
	if got := len(row.scanDestinations()); got != len(selectCols) {
		t.Errorf("scanDestinations() returns %d destinations for %d selected columns", got, len(selectCols))
	}
}

func TestMarshalReplayOptionalJSONTypedNil(t *testing.T) {
	for _, value := range []interface{}{
		nil,
		(*ToolTrace)(nil),
		([]Outcome)(nil),
		(map[string]interface{})(nil),
		(func())(nil),
		(chan int)(nil),
	} {
		encoded, err := marshalReplayOptionalJSON(value)
		if err != nil {
			t.Fatalf("marshalReplayOptionalJSON(%T): unexpected error %v", value, err)
		}
		if encoded != nil {
			t.Fatalf("marshalReplayOptionalJSON(%T) = %q, want nil", value, encoded)
		}
	}

	// Non-nil empty slices, maps, and structs still marshal to valid JSON.
	for _, tc := range []struct {
		name  string
		value interface{}
		want  string
	}{
		{"empty slice", []Outcome{}, "[]"},
		{"empty map", map[string]interface{}{}, "{}"},
		{"non-nil pointer", &ToolTrace{Flow: "client"}, `{"flow":"client"}`},
		{"struct value", ToolTrace{Flow: "client"}, `{"flow":"client"}`},
	} {
		encoded, err := marshalReplayOptionalJSON(tc.value)
		if err != nil {
			t.Fatalf("marshalReplayOptionalJSON(%s): %v", tc.name, err)
		}
		if string(encoded) != tc.want {
			t.Fatalf("marshalReplayOptionalJSON(%s) = %q, want %q", tc.name, encoded, tc.want)
		}
	}

	if nullableJSONArg(nil) != nil || nullableJSONArg([]byte{}) != nil {
		t.Fatal("nullableJSONArg must map empty or nil slices to untyped nil")
	}
	if got, ok := nullableJSONArg([]byte("{}")).([]byte); !ok || string(got) != "{}" {
		t.Fatalf("nullableJSONArg({}) = %#v, want []byte(\"{}\")", got)
	}

	nilCache, nilCost, err := marshalPostgresUsageCostJSON(UsageCost{})
	if err != nil || nilCache != nil || nilCost != nil || nullableJSONArg(nilCache) != nil || nullableJSONArg(nilCost) != nil {
		t.Fatalf("marshalPostgresUsageCostJSON(empty) = (%q, %q, %v), want nil bytes", nilCache, nilCost, err)
	}
	cacheJSON, costJSON, err := marshalPostgresUsageCostJSON(UsageCost{
		ProviderCache:  &ProviderCacheAccounting{State: "complete\x00"},
		CostAccounting: &CostAccounting{PricingSource: PricingSourceConfigured, UnpricedReason: "ok\x00"},
	})
	if err != nil || strings.Contains(string(cacheJSON), `\u0000`) || strings.Contains(string(costJSON), `\u0000`) || !json.Valid(cacheJSON) || !json.Valid(costJSON) {
		t.Fatalf("marshalPostgresUsageCostJSON(populated) = (%q, %q, %v), want sanitized valid JSON", cacheJSON, costJSON, err)
	}
}

func TestPostgresInsertOptionalJSONTypedNilArgs(t *testing.T) {
	optionalCols := []string{
		"tool_trace",
		"projection_trace",
		"session_policy",
		"route_diagnostics",
		"learning",
		"outcomes",
		"provider_cache",
		"review",
		"cost_accounting",
	}

	nilBuilt, err := newPostgresInsertRecord(Record{
		ID:        "nil-optional",
		Timestamp: time.Now().UTC(),
	})
	if err != nil {
		t.Fatalf("newPostgresInsertRecord(nil optional): %v", err)
	}
	nilArgs := nilBuilt.args()
	for _, col := range optionalCols {
		idx := columnIndex(t, col)
		if nilArgs[idx] != nil {
			t.Errorf("column %q arg = %#v (%T), want untyped nil for SQL NULL", col, nilArgs[idx], nilArgs[idx])
		}
	}

	populatedBuilt, err := newPostgresInsertRecord(Record{
		ID:               "populated-optional",
		Timestamp:        time.Now().UTC(),
		ToolTrace:        &ToolTrace{Flow: "client", OfferedTools: []string{"read"}},
		ProjectionTrace:  &projectiontrace.Trace{},
		SessionPolicy:    map[string]interface{}{},
		RouteDiagnostics: &RouteDiagnostics{SessionAction: "keep"},
		Learning:         &LearningDiagnostics{},
		Outcomes:         []Outcome{{Source: "agent", Target: "model", Verdict: "good_fit"}},
		ProviderCache:    &ProviderCacheAccounting{State: "complete"},
		Review:           &Review{Status: ReviewStatusPending},
		CostAccounting:   &CostAccounting{PricingSource: PricingSourceConfigured},
	})
	if err != nil {
		t.Fatalf("newPostgresInsertRecord(populated optional): %v", err)
	}
	populatedArgs := populatedBuilt.args()
	for _, col := range optionalCols {
		idx := columnIndex(t, col)
		raw, ok := populatedArgs[idx].([]byte)
		if !ok || len(raw) == 0 || string(raw) == "null" || !json.Valid(raw) {
			t.Errorf("column %q arg = %#v, want non-null JSON bytes", col, populatedArgs[idx])
		}
	}
}

func TestPostgresAppendOutcomeHandlesJSONBNull(t *testing.T) {
	if strings.Contains(postgresAppendOutcomeQueryTemplate, "COALESCE(outcomes") {
		t.Fatalf("AppendOutcome must not use COALESCE on outcomes (fails on 'null'::jsonb): %s", postgresAppendOutcomeQueryTemplate)
	}
	want := "CASE WHEN jsonb_typeof(outcomes) = 'array' THEN outcomes ELSE '[]'::jsonb END || $2::jsonb"
	if !strings.Contains(postgresAppendOutcomeQueryTemplate, want) {
		t.Fatalf("AppendOutcome query missing %q: %s", want, postgresAppendOutcomeQueryTemplate)
	}
}

// extractInsertColumns parses the column list between
// `INSERT INTO %s (` and `) VALUES`.
func extractInsertColumns(t *testing.T, tmpl string) []string {
	t.Helper()
	start := strings.Index(tmpl, "INSERT INTO %s (")
	if start < 0 {
		return nil
	}
	start += len("INSERT INTO %s (")
	end := strings.Index(tmpl[start:], ") VALUES")
	if end < 0 {
		return nil
	}
	return splitColumnList(tmpl[start : start+end])
}

// splitColumnList turns a comma-separated SQL column list into trimmed names,
// dropping the whitespace and newlines both literals are formatted with.
func splitColumnList(raw string) []string {
	parts := strings.Split(raw, ",")
	cols := make([]string, 0, len(parts))
	for _, p := range parts {
		trimmed := strings.TrimSpace(p)
		if trimmed == "" {
			continue
		}
		cols = append(cols, trimmed)
	}
	return cols
}

// extractInsertPlaceholders parses the $N placeholders after `VALUES (`.
func extractInsertPlaceholders(t *testing.T, tmpl string) []string {
	t.Helper()
	re := regexp.MustCompile(`\$\d+`)
	valuesIdx := strings.Index(tmpl, "VALUES (")
	if valuesIdx < 0 {
		return nil
	}
	return re.FindAllString(tmpl[valuesIdx:], -1)
}

// samplePostgresInsertArgs builds a minimal Record, runs it through the
// production insert-record builder, and returns the resulting args slice.
// We do not assert specific values — only the slice length.
func samplePostgresInsertArgs(t *testing.T) []interface{} {
	t.Helper()
	rec := Record{
		ID:        "test-id",
		Timestamp: time.Now().UTC(),
	}
	built, err := newPostgresInsertRecord(rec)
	if err != nil {
		t.Fatalf("newPostgresInsertRecord: %v", err)
	}
	return built.args()
}

func itoa(n int) string {
	if n == 0 {
		return "0"
	}
	neg := false
	if n < 0 {
		neg = true
		n = -n
	}
	var buf [20]byte
	i := len(buf)
	for n > 0 {
		i--
		buf[i] = byte('0' + n%10)
		n /= 10
	}
	if neg {
		i--
		buf[i] = '-'
	}
	return string(buf[i:])
}
