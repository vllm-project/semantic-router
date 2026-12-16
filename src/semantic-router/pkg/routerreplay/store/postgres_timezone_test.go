package store

import (
	"context"
	"os"
	"reflect"
	"regexp"
	"slices"
	"strings"
	"testing"
	"time"
)

// postgresSessionClock matches SQL that reads the database session's clock or
// date, which a zone-less column reads in the session's time zone.
var postgresSessionClock = regexp.MustCompile(`(?:^|[^.\w])(NOW\(\)|now\(\)|CURRENT_TIMESTAMP|current_timestamp|CURRENT_DATE|current_date|LOCALTIMESTAMP|localtimestamp)`)

// The replay columns hold UTC without a zone, so the store's SQL reads the
// database clock only as a UTC wall clock, whatever zone the session is in.
func TestPostgresSQLReadsTheClockInUTC(t *testing.T) {
	entries, err := os.ReadDir(".")
	if err != nil {
		t.Fatal(err)
	}
	reads := 0
	for _, entry := range entries {
		name := entry.Name()
		if !strings.HasSuffix(name, ".go") || strings.HasSuffix(name, "_test.go") {
			continue
		}
		source, err := os.ReadFile(name)
		if err != nil {
			t.Fatal(err)
		}
		for _, match := range postgresSessionClock.FindAllSubmatchIndex(source, -1) {
			reads++
			rest := strings.TrimLeft(string(source[match[3]:]), " ")
			if !strings.HasPrefix(strings.ToUpper(rest), "AT TIME ZONE 'UTC'") {
				t.Errorf("%s reads %s in the session's time zone", name, source[match[2]:match[3]])
			}
		}
	}
	if reads == 0 {
		t.Fatal("found no clock read: created_at's default reads one")
	}
}

// A window, created_at and the retention read the same rows and times in any
// session time zone (a database's sessions can default to EST5EDT), and a time
// written in another zone keeps its instant.
//
// StorageIntegration: postgres
func TestPostgresTimesIgnoreTheSessionTimeZoneIntegration(t *testing.T) {
	postgres := openPostgresReviewStore(t)
	// One connection, so the session's time zone applies to every query.
	postgres.db.SetMaxOpenConns(1)
	postgres.db.SetMaxIdleConns(1)
	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer cancel()
	inZone := func(zone string) {
		t.Helper()
		var got string
		if err := postgres.db.QueryRowContext(ctx, "SELECT set_config('TimeZone', $1, false)", zone).Scan(&got); err != nil || got != zone {
			t.Fatalf("session time zone %q: got %q, %v", zone, got, err)
		}
	}
	ids := func(records []Record) []string {
		out := make([]string, 0, len(records))
		for _, record := range records {
			out = append(out, record.ID)
		}
		slices.Sort(out)
		return out
	}

	inZone("America/New_York")
	now := time.Now().UTC().Truncate(time.Second)
	seoul := time.FixedZone("KST", 9*3600)
	written := map[string]time.Time{
		"an-hour-ago":  now.Add(-time.Hour),
		"23-hours-ago": now.Add(-23 * time.Hour).In(seoul),
		"25-hours-ago": now.Add(-25 * time.Hour),
		"2-days-ago":   now.Add(-48 * time.Hour).In(seoul),
	}
	for id, at := range written {
		record := postgresMetadataFixture()
		record.ID, record.RequestID, record.SessionID, record.Timestamp = id, id, "zones", at
		if _, err := postgres.Add(ctx, record); err != nil {
			t.Fatal(err)
		}
	}
	lastDay := []string{"23-hours-ago", "an-hour-ago"}
	for _, zone := range []string{"UTC", "America/New_York", "Asia/Shanghai"} {
		inZone(zone)
		page, err := postgres.QueryPage(ctx, QueryFilters{SessionID: "zones", Since: now.Add(-24 * time.Hour)}, 10, 0, false)
		if err != nil {
			t.Fatal(err)
		}
		if got := ids(page.Records); !reflect.DeepEqual(got, lastDay) {
			t.Fatalf("24-hour window in %s = %v, want %v", zone, got, lastDay)
		}
		for _, record := range page.Records {
			if !record.Timestamp.Equal(written[record.ID]) {
				t.Fatalf("%s reads %s in %s, written %s", record.ID, record.Timestamp, zone, written[record.ID])
			}
		}
	}

	inZone("America/New_York")
	var createdAt time.Time
	//nolint:gosec // tableName is validated by NewPostgresStore
	if err := postgres.db.QueryRowContext(ctx, "SELECT created_at FROM "+postgres.tableName+" WHERE id = $1", "an-hour-ago").Scan(&createdAt); err != nil {
		t.Fatal(err)
	}
	if off := time.Since(createdAt); off < -time.Minute || off > time.Minute {
		t.Fatalf("created_at %s is %s from the UTC clock", createdAt, off)
	}

	postgres.ttl = 24 * time.Hour
	if err := postgres.cleanupOldRecords(ctx); err != nil {
		t.Fatal(err)
	}
	inZone("UTC")
	page, err := postgres.QueryPage(ctx, QueryFilters{SessionID: "zones"}, 10, 0, false)
	if err != nil {
		t.Fatal(err)
	}
	if got := ids(page.Records); !reflect.DeepEqual(got, lastDay) {
		t.Fatalf("the retention in America/New_York kept %v, want %v", got, lastDay)
	}
}
