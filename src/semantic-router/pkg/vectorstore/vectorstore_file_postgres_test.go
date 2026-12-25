package vectorstore

import (
	"encoding/json"
	"os"
	"strings"
	"testing"

	"github.com/google/uuid"
	"github.com/lib/pq"
	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/internal/testutil/storagetest"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/postgres"
)

// StorageIntegration: postgres
func TestVectorStoreFilePostgresRegistry(t *testing.T) {
	storagetest.Require(t, "postgres")
	path := os.Getenv("VSR_TEST_POSTGRES_CONFIG")
	if path == "" {
		storagetest.Unavailable(t, "postgres", "set VSR_TEST_POSTGRES_CONFIG to a disposable database config file")
	}
	raw, err := os.ReadFile(path)
	require.NoError(t, err)
	var cfg postgres.Config
	require.NoError(t, json.Unmarshal(raw, &cfg))
	ctx := t.Context()
	suffix := strings.ReplaceAll(uuid.NewString(), "-", "")
	cfg.TableName = "stores_" + suffix
	rc, err := postgres.NewRuntimeConfig(&cfg, defaultStoreTableName)
	require.NoError(t, err)
	db, err := postgres.OpenDB(ctx, rc)
	require.NoError(t, err)
	reg := &PostgresMetadataRegistry{db: db, storeTableName: rc.TableName, fileTableName: "files_" + suffix, vsfTableName: "vsf_" + suffix}
	table := pq.QuoteIdentifier(reg.vsfTableName)
	t.Cleanup(func() {
		_, dropErr := db.Exec("DROP TABLE IF EXISTS " + table + ", " + pq.QuoteIdentifier(reg.storeTableName) + ", " + pq.QuoteIdentifier(reg.fileTableName))
		if dropErr != nil {
			t.Error(dropErr)
		}
		if closeErr := db.Close(); closeErr != nil {
			t.Error(closeErr)
		}
	})
	require.NoError(t, reg.createTables(ctx))
	require.NoError(t, reg.createTables(ctx))
	file := &VectorStoreFile{ID: "a", Object: "vector_store.file", VectorStoreID: "one", FileID: "file", Status: "in_progress", CreatedAt: 123}
	require.NoError(t, reg.SaveVectorStoreFile(ctx, file))
	var bothNull bool
	require.NoError(t, db.QueryRowContext(ctx, "SELECT chunking_strategy IS NULL AND last_error IS NULL FROM "+table+" WHERE id=$1", file.ID).Scan(&bothNull))
	require.True(t, bothNull)
	file.Status = "failed"
	file.LastError = &FileError{Code: "interrupted", Message: "ingestion interrupted by router restart"}
	require.NoError(t, json.Unmarshal([]byte(`{"type":"static","static":{"max_chunk_size_tokens":800,"chunk_overlap_tokens":0}}`), &file.ChunkingStrategy))
	require.NoError(t, reg.SaveVectorStoreFile(ctx, file))
	files, err := reg.ListVectorStoreFiles(ctx)
	require.NoError(t, err)
	require.Equal(t, []*VectorStoreFile{file}, files)
	other := &VectorStoreFile{ID: "b", Object: "vector_store.file", VectorStoreID: "one", FileID: "file", Status: "completed", CreatedAt: 456}
	err = reg.SaveVectorStoreFile(ctx, other)
	require.ErrorIs(t, err, ErrFileAlreadyAttached)
	var pgErr *pq.Error
	require.ErrorAs(t, err, &pgErr)
	require.Equal(t, pq.ErrorCode("23505"), pgErr.Code)
	other.VectorStoreID = "two"
	require.NoError(t, reg.SaveVectorStoreFile(ctx, other))
	files, err = reg.ListVectorStoreFiles(ctx)
	require.NoError(t, err)
	require.ElementsMatch(t, []*VectorStoreFile{file, other}, files)
	require.NoError(t, reg.DeleteVectorStoreFile(ctx, file.ID))
	files, err = reg.ListVectorStoreFiles(ctx)
	require.NoError(t, err)
	require.Equal(t, []*VectorStoreFile{other}, files)
	file.ID = "c"
	require.NoError(t, reg.SaveVectorStoreFile(ctx, file))
	require.NoError(t, reg.DeleteVectorStoreFilesByStore(ctx, file.VectorStoreID))
	files, err = reg.ListVectorStoreFiles(ctx)
	require.NoError(t, err)
	require.Equal(t, []*VectorStoreFile{other}, files)
}
