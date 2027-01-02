package store

import (
	"context"
	"encoding/json"
	"os"
	"strings"
	"testing"
	"time"
)

// The Router reads from the schema script itself what a current table has, so
// a column or index a later release adds can't be missed.
func TestPostgresSchemaScriptIsReadCompletely(t *testing.T) {
	query := postgresCreateTableQuery("Replay_" + strings.Repeat("x", 50))
	columns, indexes := strings.Count(query, "ADD COLUMN"), strings.Count(query, "CREATE INDEX")
	if got := len(postgresSchemaNames(query)); got != columns+indexes || columns == 0 || indexes == 0 {
		t.Errorf("found %d of %d columns and %d indexes", got, columns, indexes)
	}
	for _, name := range postgresSchemaNames(query)[columns:] {
		if name != strings.ToLower(name) || len(name) != 63 {
			t.Errorf("PostgreSQL stores no index as %s", name)
		}
	}
	if got := strings.Count(query, "ALTER TABLE") - columns; got != 2 {
		t.Errorf("%d statements change a column, but schemaCurrent knows two: a table that has every column would not get the others", got)
	}
}

// A new table gets the whole schema, and one from an earlier release what it
// lacks. A current table is left alone, so a backup or a report that is still
// reading it doesn't hold up a Router that opens it.
//
// StorageIntegration: postgres
func TestPostgresStoreBringsItsTableUpToDateIntegration(t *testing.T) {
	first := openPostgresReviewStore(t)
	var cfg PostgresConfig
	if err := json.Unmarshal([]byte(os.Getenv("ROUTER_REPLAY_TEST_POSTGRES_CONFIG")), &cfg); err != nil {
		t.Fatal(err)
	}
	cfg.TableName = strings.ToUpper(first.tableName) // the same table to PostgreSQL
	ctx, cancel := context.WithTimeout(context.Background(), time.Minute)
	defer cancel()
	wantCurrent := func(want bool) {
		t.Helper()
		current, err := first.schemaCurrent(ctx, postgresCreateTableQuery(cfg.TableName))
		if err != nil || current != want {
			t.Fatalf("current = %t, %v; want %t", current, err, want)
		}
	}
	openAndAdd := func(id string) {
		t.Helper()
		opened, err := NewPostgresStore(&cfg, 0, false)
		if err != nil {
			t.Fatal(err)
		}
		defer func() { _ = opened.Close() }()
		record := postgresMetadataFixture()
		record.ID = id
		if _, err := opened.Add(ctx, record); err != nil {
			t.Fatal(err)
		}
	}

	wantCurrent(true)
	openAndAdd("a current table")
	for name, statement := range map[string]string{
		"no turn_id":               "ALTER TABLE {{table}} DROP COLUMN turn_id",
		"no review":                "ALTER TABLE {{table}} DROP COLUMN review",
		"no index":                 "DROP INDEX idx_{{table}}_parent_turn_timestamp",
		"a short recipe":           "ALTER TABLE {{table}} ALTER COLUMN recipe TYPE VARCHAR(255)",
		"created_at in local time": "ALTER TABLE {{table}} ALTER COLUMN created_at SET DEFAULT NOW()",
	} {
		t.Run(name, func(t *testing.T) {
			if _, err := first.db.ExecContext(ctx, strings.ReplaceAll(statement, "{{table}}", cfg.TableName)); err != nil {
				t.Fatal(err)
			}
			wantCurrent(false)
			openAndAdd(name)
			wantCurrent(true)
		})
	}

	reader, err := first.db.BeginTx(ctx, nil)
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = reader.Rollback() }()
	var count int
	//nolint:gosec // tableName is validated by NewPostgresStore
	if err := reader.QueryRowContext(ctx, "SELECT count(*) FROM "+cfg.TableName).Scan(&count); err != nil || count != 6 {
		t.Fatalf("count = %d, %v; want the 6 records", count, err)
	}
	openAndAdd("a table that is being read")
}
