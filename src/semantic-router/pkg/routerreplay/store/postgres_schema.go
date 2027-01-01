package store

import (
	"context"
	"errors"
	"regexp"
	"strings"
)

// postgresMaxIdentifier is the length PostgreSQL cuts names to.
const postgresMaxIdentifier = 63

var (
	postgresAddedColumn  = regexp.MustCompile(`ADD COLUMN IF NOT EXISTS (\w+)`)
	postgresCreatedIndex = regexp.MustCompile(`CREATE INDEX IF NOT EXISTS (\w+)`)
)

// schemaCurrent reads from the catalog whether the table exists and query, the
// schema script, would change nothing. The script's ALTER TABLE waits for every
// read of the table to end, even when it changes nothing, and all other
// statements on the table wait behind it, so a current table is left alone.
func (p *PostgresStore) schemaCurrent(ctx context.Context, query string) (_ bool, err error) {
	rows, err := p.db.QueryContext(ctx, `
		SELECT a.attname, format_type(a.atttypid, a.atttypmod), COALESCE(pg_get_expr(d.adbin, d.adrelid), '')
		FROM pg_attribute a LEFT JOIN pg_attrdef d ON d.adrelid = a.attrelid AND d.adnum = a.attnum
		WHERE a.attrelid = to_regclass($1) AND a.attnum > 0 AND NOT a.attisdropped
		UNION ALL
		SELECT c.relname, 'index', '' FROM pg_index i JOIN pg_class c ON c.oid = i.indexrelid
		WHERE i.indrelid = to_regclass($1)`, p.tableName)
	if err != nil {
		return false, err
	}
	defer func() { err = errors.Join(err, rows.Close()) }()
	types, defaults := map[string]string{}, map[string]string{}
	for rows.Next() {
		var name, columnType, columnDefault string
		if err = rows.Scan(&name, &columnType, &columnDefault); err != nil {
			return false, err
		}
		types[name], defaults[name] = columnType, columnDefault
	}
	current := types["recipe"] == "text" && strings.Contains(defaults["created_at"], "UTC")
	for _, name := range postgresSchemaNames(query) {
		current = current && types[name] != ""
	}
	return current, rows.Err()
}

// postgresSchemaNames lists the columns and indexes the schema script adds
// under the names PostgreSQL stores: in lower case, and cut to its limit.
func postgresSchemaNames(query string) (names []string) {
	for _, added := range []*regexp.Regexp{postgresAddedColumn, postgresCreatedIndex} {
		for _, match := range added.FindAllStringSubmatch(query, -1) {
			name := strings.ToLower(match[1])
			names = append(names, name[:min(len(name), postgresMaxIdentifier)])
		}
	}
	return names
}
