package auth

import (
	"database/sql"
	"strings"

	sqlite3 "github.com/mattn/go-sqlite3"
)

// sqliteDriverName is the SQLite driver the auth store opens with: the stock
// go-sqlite3 driver plus a unicode_lower(text) SQL function backed by
// strings.ToLower. SQLite's built-in LOWER() folds ASCII A-Z only, so a query
// folded with strings.ToLower missed a stored value with a non-ASCII capital
// (for example "émile" against "Émile Zola"). The search predicates fold both
// sides through unicode_lower.
const sqliteDriverName = "sqlite3_auth_unicode"

func init() {
	sql.Register(sqliteDriverName, &sqlite3.SQLiteDriver{
		ConnectHook: func(conn *sqlite3.SQLiteConn) error {
			return conn.RegisterFunc("unicode_lower", strings.ToLower, true)
		},
	})
}
