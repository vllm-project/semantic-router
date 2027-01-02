//go:build !windows

package memory

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"testing"
	"time"

	"github.com/milvus-io/milvus-proto/go-api/v2/milvuspb"
	"github.com/milvus-io/milvus-proto/go-api/v2/msgpb"
	"github.com/milvus-io/milvus-sdk-go/v2/client"
	"github.com/milvus-io/milvus-sdk-go/v2/entity"
	"github.com/milvus-io/milvus-sdk-go/v2/merr"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
)

const testUpdateClaimsCollection = "sr_memory_updates_42"

// MockMilvusClient facilitates testing without a running Milvus instance
type MockMilvusClient struct {
	// Keep claim traffic separate from the memory row hooks and counters.
	updateClaims            map[string]map[string]string
	updateTransportErr      error
	SearchFunc              func(ctx context.Context, coll string, parts []string, expr string, out []string, vectors []entity.Vector, vField string, mType entity.MetricType, topK int, sp entity.SearchParam, opts ...client.SearchQueryOptionFunc) ([]client.SearchResult, error)
	HasCollectionFunc       func(ctx context.Context, coll string) (bool, error)
	InsertFunc              func(ctx context.Context, coll string, part string, cols ...entity.Column) (entity.Column, error)
	UpsertFunc              func(ctx context.Context, coll string, part string, cols ...entity.Column) (entity.Column, error)
	DeleteFunc              func(ctx context.Context, coll string, part string, expr string) error
	QueryFunc               func(ctx context.Context, coll string, parts []string, expr string, out []string, opts ...client.SearchQueryOptionFunc) (client.ResultSet, error)
	CreateCollectionFunc    func(ctx context.Context, schema *entity.Schema, shardNum int32, opts ...client.CreateCollectionOption) error
	DescribeCollectionFunc  func(ctx context.Context, coll string) (*entity.Collection, error)
	SearchCallCount         int
	InsertCallCount         int
	UpsertCallCount         int
	DeleteCallCount         int
	QueryCallCount          int
	LoadCollectionCallCount int
	CapturedSchema          *entity.Schema // Captures schema passed to CreateCollection
}

func (m *MockMilvusClient) Search(ctx context.Context, coll string, parts []string, expr string, out []string, vectors []entity.Vector, vField string, mType entity.MetricType, topK int, sp entity.SearchParam, opts ...client.SearchQueryOptionFunc) ([]client.SearchResult, error) {
	m.SearchCallCount++
	if m.SearchFunc != nil {
		return m.SearchFunc(ctx, coll, parts, expr, out, vectors, vField, mType, topK, sp, opts...)
	}
	return nil, errors.New("SearchFunc not implemented")
}

func (m *MockMilvusClient) HasCollection(ctx context.Context, coll string) (bool, error) {
	if m.HasCollectionFunc != nil {
		return m.HasCollectionFunc(ctx, coll)
	}
	return true, nil
}

// Stub out other required methods to satisfy client.Client interface
func (m *MockMilvusClient) Close() error { return nil }

func (m *MockMilvusClient) CheckHealth(context.Context) (*entity.MilvusState, error) { return nil, nil }
func (m *MockMilvusClient) UsingDatabase(context.Context, string) error              { return nil }
func (m *MockMilvusClient) ListDatabases(context.Context) ([]entity.Database, error) { return nil, nil }

func (m *MockMilvusClient) CreateDatabase(context.Context, string, ...client.CreateDatabaseOption) error {
	return nil
}

func (m *MockMilvusClient) DropDatabase(context.Context, string, ...client.DropDatabaseOption) error {
	return nil
}

func (m *MockMilvusClient) AlterDatabase(context.Context, string, ...entity.DatabaseAttribute) error {
	return nil
}

func (m *MockMilvusClient) DescribeDatabase(context.Context, string) (*entity.Database, error) {
	return nil, nil
}

func (m *MockMilvusClient) NewCollection(context.Context, string, int64, ...client.CreateCollectionOption) error {
	return nil
}

func (m *MockMilvusClient) ListCollections(context.Context, ...client.ListCollectionOption) ([]*entity.Collection, error) {
	return nil, nil
}

func (m *MockMilvusClient) CreateCollection(ctx context.Context, schema *entity.Schema, shardNum int32, opts ...client.CreateCollectionOption) error {
	m.CapturedSchema = schema
	if m.CreateCollectionFunc != nil {
		return m.CreateCollectionFunc(ctx, schema, shardNum, opts...)
	}
	return nil
}

func (m *MockMilvusClient) DescribeCollection(ctx context.Context, collection string) (*entity.Collection, error) {
	if m.DescribeCollectionFunc != nil {
		return m.DescribeCollectionFunc(ctx, collection)
	}
	return nil, nil
}

func (m *MockMilvusClient) DropCollection(context.Context, string, ...client.DropCollectionOption) error {
	return nil
}

func (m *MockMilvusClient) GetCollectionStatistics(context.Context, string) (map[string]string, error) {
	return nil, nil
}

func (m *MockMilvusClient) LoadCollection(context.Context, string, bool, ...client.LoadCollectionOption) error {
	m.LoadCollectionCallCount++
	return nil
}

func (m *MockMilvusClient) ReleaseCollection(context.Context, string, ...client.ReleaseCollectionOption) error {
	return nil
}
func (m *MockMilvusClient) RenameCollection(context.Context, string, string) error { return nil }
func (m *MockMilvusClient) AlterCollection(context.Context, string, ...entity.CollectionAttribute) error {
	return nil
}
func (m *MockMilvusClient) CreateAlias(context.Context, string, string) error { return nil }
func (m *MockMilvusClient) DropAlias(context.Context, string) error           { return nil }
func (m *MockMilvusClient) AlterAlias(context.Context, string, string) error  { return nil }
func (m *MockMilvusClient) GetReplicas(context.Context, string) ([]*entity.ReplicaGroup, error) {
	return nil, nil
}

func (m *MockMilvusClient) BackupRBAC(context.Context) (*entity.RBACMeta, error)   { return nil, nil }
func (m *MockMilvusClient) RestoreRBAC(context.Context, *entity.RBACMeta) error    { return nil }
func (m *MockMilvusClient) CreateCredential(context.Context, string, string) error { return nil }
func (m *MockMilvusClient) UpdateCredential(context.Context, string, string, string) error {
	return nil
}
func (m *MockMilvusClient) DeleteCredential(context.Context, string) error       { return nil }
func (m *MockMilvusClient) ListCredUsers(context.Context) ([]string, error)      { return nil, nil }
func (m *MockMilvusClient) CreateRole(context.Context, string) error             { return nil }
func (m *MockMilvusClient) DropRole(context.Context, string) error               { return nil }
func (m *MockMilvusClient) AddUserRole(context.Context, string, string) error    { return nil }
func (m *MockMilvusClient) RemoveUserRole(context.Context, string, string) error { return nil }
func (m *MockMilvusClient) ListRoles(context.Context) ([]entity.Role, error)     { return nil, nil }
func (m *MockMilvusClient) ListUsers(context.Context) ([]entity.User, error)     { return nil, nil }
func (m *MockMilvusClient) Grant(context.Context, string, entity.PriviledgeObjectType, string, string, ...entity.OperatePrivilegeOption) error {
	return nil
}

func (m *MockMilvusClient) Revoke(context.Context, string, entity.PriviledgeObjectType, string, string, ...entity.OperatePrivilegeOption) error {
	return nil
}

func (m *MockMilvusClient) ListGrant(context.Context, string, string, string, string) ([]entity.RoleGrants, error) {
	return nil, nil
}

func (m *MockMilvusClient) ListGrants(context.Context, string, string) ([]entity.RoleGrants, error) {
	return nil, nil
}

func (m *MockMilvusClient) CreatePartition(context.Context, string, string, ...client.CreatePartitionOption) error {
	return nil
}

func (m *MockMilvusClient) DropPartition(context.Context, string, string, ...client.DropPartitionOption) error {
	return nil
}

func (m *MockMilvusClient) ShowPartitions(context.Context, string) ([]*entity.Partition, error) {
	return nil, nil
}

func (m *MockMilvusClient) HasPartition(context.Context, string, string) (bool, error) {
	return false, nil
}

func (m *MockMilvusClient) LoadPartitions(context.Context, string, []string, bool, ...client.LoadPartitionsOption) error {
	return nil
}

func (m *MockMilvusClient) ReleasePartitions(context.Context, string, []string, ...client.ReleasePartitionsOption) error {
	return nil
}

func (m *MockMilvusClient) GetPersistentSegmentInfo(context.Context, string) ([]*entity.Segment, error) {
	return nil, nil
}

func (m *MockMilvusClient) CreateIndex(context.Context, string, string, entity.Index, bool, ...client.IndexOption) error {
	return nil
}

func (m *MockMilvusClient) DescribeIndex(context.Context, string, string, ...client.IndexOption) ([]entity.Index, error) {
	return nil, nil
}

func (m *MockMilvusClient) DropIndex(context.Context, string, string, ...client.IndexOption) error {
	return nil
}

func (m *MockMilvusClient) GetIndexState(context.Context, string, string, ...client.IndexOption) (entity.IndexState, error) {
	return 0, nil
}

func (m *MockMilvusClient) AlterIndex(context.Context, string, string, ...client.IndexOption) error {
	return nil
}

func (m *MockMilvusClient) GetIndexBuildProgress(context.Context, string, string, ...client.IndexOption) (int64, int64, error) {
	return 0, 0, nil
}

func (m *MockMilvusClient) Insert(ctx context.Context, coll string, part string, cols ...entity.Column) (entity.Column, error) {
	if claims, ok := m.updateClaims[coll]; ok {
		claim := cols[0].(*entity.ColumnVarChar).Data()[0]
		claims[claim] = cols[1].(*entity.ColumnVarChar).Data()[0]
		return cols[0], nil
	}
	m.InsertCallCount++
	if m.InsertFunc != nil {
		return m.InsertFunc(ctx, coll, part, cols...)
	}
	return nil, nil
}

func (m *MockMilvusClient) Flush(context.Context, string, bool, ...client.FlushOption) error {
	return nil
}

func (m *MockMilvusClient) FlushV2(context.Context, string, bool, ...client.FlushOption) ([]int64, []int64, int64, map[string]msgpb.MsgPosition, error) {
	return nil, nil, 0, make(map[string]msgpb.MsgPosition), nil
}

func (m *MockMilvusClient) DeleteByPks(ctx context.Context, coll, _ string, ids entity.Column) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	if claims, ok := m.updateClaims[coll]; ok {
		delete(claims, ids.(*entity.ColumnVarChar).Data()[0])
	}
	return nil
}

func (m *MockMilvusClient) Delete(ctx context.Context, coll string, part string, expr string) error {
	m.DeleteCallCount++
	if m.DeleteFunc != nil {
		return m.DeleteFunc(ctx, coll, part, expr)
	}
	return nil
}

func (m *MockMilvusClient) Upsert(ctx context.Context, coll string, part string, cols ...entity.Column) (entity.Column, error) {
	m.UpsertCallCount++
	if m.UpsertFunc != nil {
		return m.UpsertFunc(ctx, coll, part, cols...)
	}
	return nil, nil
}

func (m *MockMilvusClient) UpsertOnce(ctx context.Context, collection string, cols ...entity.Column) (*milvuspb.MutationResult, error) {
	if m.updateTransportErr != nil {
		m.UpsertCallCount++
		return nil, m.updateTransportErr
	}
	// The existing row hook models a server-side acceptance or rejection.
	_, err := m.Upsert(ctx, collection, "", cols...)
	return &milvuspb.MutationResult{Status: merr.Status(err)}, nil
}

func (m *MockMilvusClient) QueryByPks(context.Context, string, []string, entity.Column, []string, ...client.SearchQueryOptionFunc) (client.ResultSet, error) {
	return nil, nil
}

func (m *MockMilvusClient) Query(ctx context.Context, coll string, parts []string, expr string, out []string, opts ...client.SearchQueryOptionFunc) (client.ResultSet, error) {
	if claims, ok := m.updateClaims[coll]; ok {
		var ids []string
		for claim, id := range claims {
			if expr == milvusEqString("memory_id", id) {
				ids = append(ids, claim)
			}
		}
		return client.ResultSet{entity.NewColumnVarChar("claim_id", ids)}, nil
	}
	m.QueryCallCount++
	if m.QueryFunc != nil {
		return m.QueryFunc(ctx, coll, parts, expr, out, opts...)
	}
	return nil, nil
}

func (m *MockMilvusClient) Get(context.Context, string, entity.Column, ...client.GetOption) (client.ResultSet, error) {
	return nil, nil
}

func (m *MockMilvusClient) QueryIterator(context.Context, *client.QueryIteratorOption) (*client.QueryIterator, error) {
	return nil, nil
}

func (m *MockMilvusClient) CalcDistance(context.Context, string, []string, entity.MetricType, entity.Column, entity.Column) (entity.Column, error) {
	return nil, nil
}

func (m *MockMilvusClient) CreateCollectionByRow(context.Context, entity.Row, int32) error {
	return nil
}

func (m *MockMilvusClient) InsertByRows(context.Context, string, string, []entity.Row) (entity.Column, error) {
	return nil, nil
}

func (m *MockMilvusClient) InsertRows(context.Context, string, string, []interface{}) (entity.Column, error) {
	return nil, nil
}

func (m *MockMilvusClient) ManualCompaction(context.Context, string, time.Duration) (int64, error) {
	return 0, nil
}

func (m *MockMilvusClient) GetCompactionState(context.Context, int64) (entity.CompactionState, error) {
	return 0, nil
}

func (m *MockMilvusClient) GetCompactionStateWithPlans(context.Context, int64) (entity.CompactionState, []entity.CompactionPlan, error) {
	return 0, nil, nil
}

func (m *MockMilvusClient) BulkInsert(context.Context, string, string, []string, ...client.BulkInsertOption) (int64, error) {
	return 0, nil
}

func (m *MockMilvusClient) GetBulkInsertState(context.Context, int64) (*entity.BulkInsertTaskState, error) {
	return nil, nil
}

func (m *MockMilvusClient) ListBulkInsertTasks(context.Context, string, int64) ([]*entity.BulkInsertTaskState, error) {
	return nil, nil
}

func (m *MockMilvusClient) CreateResourceGroup(context.Context, string, ...client.CreateResourceGroupOption) error {
	return nil
}

func (m *MockMilvusClient) UpdateResourceGroups(context.Context, ...client.UpdateResourceGroupsOption) error {
	return nil
}
func (m *MockMilvusClient) DropResourceGroup(context.Context, string) error { return nil }
func (m *MockMilvusClient) DescribeResourceGroup(context.Context, string) (*entity.ResourceGroup, error) {
	return nil, nil
}

func (m *MockMilvusClient) ListResourceGroups(context.Context) ([]string, error)      { return nil, nil }
func (m *MockMilvusClient) TransferNode(context.Context, string, string, int32) error { return nil }
func (m *MockMilvusClient) TransferReplica(context.Context, string, string, string, int64) error {
	return nil
}

func (m *MockMilvusClient) DescribeUser(context.Context, string) (entity.UserDescription, error) {
	return entity.UserDescription{}, nil
}

func (m *MockMilvusClient) DescribeUsers(context.Context) ([]entity.UserDescription, error) {
	return nil, nil
}

func (m *MockMilvusClient) GetLoadingProgress(context.Context, string, []string) (int64, error) {
	return 0, nil
}

func (m *MockMilvusClient) GetLoadState(context.Context, string, []string) (entity.LoadState, error) {
	return 0, nil
}
func (m *MockMilvusClient) GetVersion(context.Context) (string, error) { return "", nil }
func (m *MockMilvusClient) HybridSearch(context.Context, string, []string, int, []string, client.Reranker, []*client.ANNSearchRequest, ...client.SearchQueryOptionFunc) ([]client.SearchResult, error) {
	return nil, nil
}

func (m *MockMilvusClient) ReplicateMessage(context.Context, string, uint64, uint64, [][]byte, []*msgpb.MsgPosition, []*msgpb.MsgPosition, ...client.ReplicateMessageOption) (*entity.MessageInfo, error) {
	return nil, nil
}

func setupTestStore() (*MilvusStore, *MockMilvusClient) {
	mockClient := &MockMilvusClient{updateClaims: map[string]map[string]string{testUpdateClaimsCollection: {}}}
	// The qwen3 model type stores the test provider's full output
	testEmbeddingConfig := EmbeddingConfig{
		Provider:   memoryTestEmbeddingProvider(),
		Deployment: "qwen3-embedding",
	}
	mockClient.DescribeCollectionFunc = func(_ context.Context, collection string) (*entity.Collection, error) {
		return &entity.Collection{ID: 42, Name: collection, Schema: memoryCollectionSchema(collection, testEmbeddingConfig.Provider.Dimension())}, nil
	}
	options := MilvusStoreOptions{
		Client:          mockClient,
		CollectionName:  "test_memories",
		Config:          DefaultMemoryConfig(),
		Enabled:         true,
		EmbeddingConfig: &testEmbeddingConfig,
	}
	store, _ := NewMilvusStore(options)
	return store, mockClient
}

func TestMilvusStore_Retrieve_InflateJSONMetadata(t *testing.T) {
	store, mockClient := setupTestStore()
	ctx := context.Background()
	createdAt := time.Date(2026, time.September, 30, 12, 0, 0, 0, time.UTC)

	mockResults := []client.SearchResult{
		{
			ResultCount: 1,
			Scores:      []float32{0.95},
			Fields: []entity.Column{
				entity.NewColumnVarChar("id", []string{"mem_1"}),
				entity.NewColumnVarChar("content", []string{"The budget is $50k"}),
				entity.NewColumnVarChar("memory_type", []string{"semantic"}),
				entity.NewColumnVarChar("metadata", []string{`{"source":"slack","importance":"high","created_by_user_id":"user-origin","conversation_id":"conversation-123","created_via":"llm_extraction"}`}),
				entity.NewColumnInt64("created_at", []int64{createdAt.Unix()}),
			},
		},
	}

	mockClient.SearchFunc = func(ctx context.Context, coll string, parts []string, expr string, out []string, vectors []entity.Vector, vField string, mType entity.MetricType, topK int, sp entity.SearchParam, opts ...client.SearchQueryOptionFunc) ([]client.SearchResult, error) {
		assert.Contains(t, out, "created_at")
		// Verify TopK floor of 20 (default limit 5 * 4 = 20, or minimum 20)
		assert.GreaterOrEqual(t, topK, 20, "Expected topK to be at least 20, got %d", topK)
		return mockResults, nil
	}

	results, err := store.Retrieve(ctx, RetrieveOptions{Query: "budget", UserID: "u1", Limit: 5})
	require.NoError(t, err)
	require.Len(t, results, 1)

	// Verify Memory structure and metadata inflation
	require.NotNil(t, results[0].Memory)
	assert.Equal(t, "mem_1", results[0].Memory.ID)
	assert.Equal(t, "The budget is $50k", results[0].Memory.Content)
	assert.Equal(t, MemoryTypeSemantic, results[0].Memory.Type)
	assert.Equal(t, "slack", results[0].Memory.Source)
	assert.Equal(t, time.Unix(createdAt.Unix(), 0), results[0].Memory.CreatedAt)
	assert.Equal(t, "user-origin", results[0].Memory.CreatedByUserID)
	assert.Equal(t, "conversation-123", results[0].Memory.ConversationID)
	assert.Equal(t, "llm_extraction", results[0].Memory.CreatedVia)
	assert.Equal(t, float32(0.95), results[0].Score)
	// Note: "importance": "high" is a string, so it won't be set in Memory.Importance (which is float32)
}

func TestMilvusSameSecondCorrection(t *testing.T) {
	store, mock := setupTestStore()
	var row client.ResultSet
	mock.InsertFunc = func(_ context.Context, _, _ string, fields ...entity.Column) (entity.Column, error) {
		row = fields
		return nil, nil
	}
	mock.UpsertFunc = mock.InsertFunc
	mock.QueryFunc = func(_ context.Context, _ string, _ []string, _ string, _ []string, _ ...client.SearchQueryOptionFunc) (client.ResultSet, error) {
		return row, nil
	}
	mock.SearchFunc = func(_ context.Context, _ string, _ []string, _ string, _ []string, _ []entity.Vector, _ string, _ entity.MetricType, _ int, _ entity.SearchParam, _ ...client.SearchQueryOptionFunc) ([]client.SearchResult, error) {
		return []client.SearchResult{{Fields: row, ResultCount: 1, Scores: []float32{0.8}}}, nil
	}
	second := time.Now().Add(-time.Hour).Truncate(time.Second)
	read := func(t *testing.T, id, content string, offset time.Duration, legacy bool) *RetrieveResult {
		t.Helper()
		at := second.Add(offset)
		mem := &Memory{ID: id, Content: content, UserID: "user", Source: turnChunkSource, CreatedAt: at}
		require.NoError(t, store.Store(t.Context(), mem))
		for i, col := range row {
			if col.Name() == "metadata" && legacy {
				row[i] = entity.NewColumnVarChar("metadata", []string{`{"source":"conversation","user_id":"user"}`})
				at = second
			}
			if col.Name() == "created_at" {
				seconds, err := col.(*entity.ColumnInt64).ValueByIdx(0)
				require.NoError(t, err)
				require.Equal(t, second.Unix(), seconds, "the Milvus column remains Unix seconds")
			}
		}
		got, err := store.Get(t.Context(), id)
		require.NoError(t, err)
		listed, err := store.List(t.Context(), ListOptions{UserID: "user"})
		require.NoError(t, err)
		require.Len(t, listed.Memories, 1)
		require.NoError(t, store.Update(t.Context(), id, &Memory{Importance: 0.8}))
		recalled, err := store.Retrieve(t.Context(), RetrieveOptions{Query: "residence", UserID: "user"})
		require.NoError(t, err)
		require.Len(t, recalled, 1)
		for _, result := range []*Memory{got, listed.Memories[0], recalled[0].Memory} {
			assert.True(t, result.CreatedAt.Equal(at), "got %s, want %s", result.CreatedAt, at)
		}
		// The retrieval cache serializes the results before reflection sees them.
		cached, err := json.Marshal(recalled[0])
		require.NoError(t, err)
		var result RetrieveResult
		require.NoError(t, json.Unmarshal(cached, &result))
		return &result
	}
	for _, tc := range []struct {
		name                 string
		oldTime, newTime     time.Duration
		oldLegacy, newLegacy bool
		hide                 bool
	}{
		{"consecutive nanoseconds", 123, 124, false, false, true},
		{"exact second is known", 0, 1, false, false, true},
		{"correction actually earlier", 124, 123, false, false, false},
		{"indistinguishable times", 124, 124, false, false, false},
		{"legacy pair", 0, 0, true, true, false},
		{"one unknown fraction", 0, 123, true, false, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			old := read(t, "z", bostonTurn, tc.oldTime, tc.oldLegacy)
			move := read(t, "a", denverTurn, tc.newTime, tc.newLegacy)
			kept := NewReflectionGate(config.MemoryReflectionConfig{}, nil).Filter([]*RetrieveResult{move, old})
			var contents []string
			for _, result := range kept {
				contents = append(contents, result.Memory.Content)
			}
			want := []string{denverTurn}
			if !tc.hide {
				want = append(want, bostonTurn)
			}
			assert.ElementsMatch(t, want, contents)
		})
	}
}

func TestMemoryMetadataJSON_ProvenanceRoundTrip(t *testing.T) {
	input := &Memory{
		UserID:          "owner",
		CreatedByUserID: "user-origin",
		ConversationID:  "conversation-123",
		CreatedVia:      "llm_extraction",
	}

	raw, err := memoryMetadataJSON(input)
	require.NoError(t, err)

	var metadata map[string]interface{}
	require.NoError(t, json.Unmarshal(raw, &metadata))
	assert.Equal(t, "user-origin", metadata["created_by_user_id"])
	assert.Equal(t, "conversation-123", metadata["conversation_id"])
	assert.Equal(t, "llm_extraction", metadata["created_via"])

	got := &Memory{}
	populateMemoryFromMetadataString(got, string(raw))
	assert.Equal(t, input.CreatedByUserID, got.CreatedByUserID)
	assert.Equal(t, input.ConversationID, got.ConversationID)
	assert.Equal(t, input.CreatedVia, got.CreatedVia)
}

func TestMilvusStore_Retrieve_FilterByThreshold(t *testing.T) {
	store, mockClient := setupTestStore()
	ctx := context.Background()

	mockResults := []client.SearchResult{
		{
			ResultCount: 2,
			Scores:      []float32{0.85, 0.45}, // 0.45 should be dropped
			Fields: []entity.Column{
				entity.NewColumnVarChar("id", []string{"id1", "id2"}),
				entity.NewColumnVarChar("content", []string{"c1", "c2"}),
				entity.NewColumnVarChar("memory_type", []string{"semantic", "semantic"}),
			},
		},
	}

	mockClient.SearchFunc = func(ctx context.Context, coll string, parts []string, expr string, out []string, vectors []entity.Vector, vField string, mType entity.MetricType, topK int, sp entity.SearchParam, opts ...client.SearchQueryOptionFunc) ([]client.SearchResult, error) {
		return mockResults, nil
	}

	results, err := store.Retrieve(ctx, RetrieveOptions{
		Query: "test", UserID: "u1", Threshold: 0.6,
	})
	require.NoError(t, err)
	require.Len(t, results, 1)
	require.NotNil(t, results[0].Memory)
	assert.Equal(t, "id1", results[0].Memory.ID)
	assert.Equal(t, float32(0.85), results[0].Score)
}

func TestMilvusStore_Retrieve_DefaultThreshold(t *testing.T) {
	store, mockClient := setupTestStore()
	ctx := context.Background()

	// DefaultMemoryConfig has DefaultSimilarityThreshold: 0.70
	mockResults := []client.SearchResult{
		{
			ResultCount: 3,
			Scores:      []float32{0.85, 0.75, 0.45}, // 0.45 should be dropped with default 0.70
			Fields: []entity.Column{
				entity.NewColumnVarChar("id", []string{"id1", "id2", "id3"}),
				entity.NewColumnVarChar("content", []string{"c1", "c2", "c3"}),
				entity.NewColumnVarChar("memory_type", []string{"semantic", "semantic", "semantic"}),
			},
		},
	}

	mockClient.SearchFunc = func(ctx context.Context, coll string, parts []string, expr string, out []string, vectors []entity.Vector, vField string, mType entity.MetricType, topK int, sp entity.SearchParam, opts ...client.SearchQueryOptionFunc) ([]client.SearchResult, error) {
		return mockResults, nil
	}

	// Test with Threshold = 0 (should use default 0.70)
	results, err := store.Retrieve(ctx, RetrieveOptions{
		Query: "test", UserID: "u1", Threshold: 0,
	})
	require.NoError(t, err)
	require.Len(t, results, 2, "Should filter out score 0.45 with default threshold 0.70")

	// Verify all results meet default threshold
	for _, result := range results {
		assert.GreaterOrEqual(t, result.Score, float32(0.70),
			"Result score %.4f should be >= default threshold 0.70", result.Score)
	}
}

func TestMilvusStore_Retrieve_ThresholdBoundary(t *testing.T) {
	store, mockClient := setupTestStore()
	ctx := context.Background()

	mockResults := []client.SearchResult{
		{
			ResultCount: 3,
			Scores:      []float32{0.85, 0.60, 0.59}, // Test boundary at 0.6
			Fields: []entity.Column{
				entity.NewColumnVarChar("id", []string{"id1", "id2", "id3"}),
				entity.NewColumnVarChar("content", []string{"c1", "c2", "c3"}),
				entity.NewColumnVarChar("memory_type", []string{"semantic", "semantic", "semantic"}),
			},
		},
	}

	mockClient.SearchFunc = func(ctx context.Context, coll string, parts []string, expr string, out []string, vectors []entity.Vector, vField string, mType entity.MetricType, topK int, sp entity.SearchParam, opts ...client.SearchQueryOptionFunc) ([]client.SearchResult, error) {
		return mockResults, nil
	}

	// Test with threshold exactly at 0.6
	results, err := store.Retrieve(ctx, RetrieveOptions{
		Query: "test", UserID: "u1", Threshold: 0.6,
	})
	require.NoError(t, err)

	// Should include 0.85 and 0.60, exclude 0.59
	require.Len(t, results, 2, "Should include scores >= 0.6")

	// Verify all results meet threshold
	for _, result := range results {
		assert.GreaterOrEqual(t, result.Score, float32(0.6),
			"Result score %.4f should be >= 0.6 threshold", result.Score)
	}

	// Verify specific scores
	scores := make([]float32, len(results))
	for i, r := range results {
		scores[i] = r.Score
	}
	assert.Contains(t, scores, float32(0.85), "Should include high score")
	assert.Contains(t, scores, float32(0.60), "Should include boundary score")
	assert.NotContains(t, scores, float32(0.59), "Should exclude score below threshold")
}

func TestMilvusStore_Retrieve_DifferentThresholdValues(t *testing.T) {
	store, mockClient := setupTestStore()
	ctx := context.Background()

	mockResults := []client.SearchResult{
		{
			ResultCount: 4,
			Scores:      []float32{0.95, 0.75, 0.55, 0.35},
			Fields: []entity.Column{
				entity.NewColumnVarChar("id", []string{"id1", "id2", "id3", "id4"}),
				entity.NewColumnVarChar("content", []string{"c1", "c2", "c3", "c4"}),
				entity.NewColumnVarChar("memory_type", []string{"semantic", "semantic", "semantic", "semantic"}),
			},
		},
	}

	mockClient.SearchFunc = func(ctx context.Context, coll string, parts []string, expr string, out []string, vectors []entity.Vector, vField string, mType entity.MetricType, topK int, sp entity.SearchParam, opts ...client.SearchQueryOptionFunc) ([]client.SearchResult, error) {
		return mockResults, nil
	}

	// Test with low threshold (0.3)
	resultsLow, err := store.Retrieve(ctx, RetrieveOptions{
		Query: "test", UserID: "u1", Threshold: 0.3,
	})
	require.NoError(t, err)

	// Test with default threshold (0.6)
	resultsDefault, err := store.Retrieve(ctx, RetrieveOptions{
		Query: "test", UserID: "u1", Threshold: 0.6,
	})
	require.NoError(t, err)

	// Test with high threshold (0.8)
	resultsHigh, err := store.Retrieve(ctx, RetrieveOptions{
		Query: "test", UserID: "u1", Threshold: 0.8,
	})
	require.NoError(t, err)

	// Verify threshold ordering: more results with lower threshold
	assert.GreaterOrEqual(t, len(resultsLow), len(resultsDefault),
		"Lower threshold (0.3) should return more or equal results than default (0.6)")
	assert.GreaterOrEqual(t, len(resultsDefault), len(resultsHigh),
		"Default threshold (0.6) should return more or equal results than high (0.8)")

	// Verify all results meet their respective thresholds
	for _, result := range resultsLow {
		assert.GreaterOrEqual(t, result.Score, float32(0.3))
	}
	for _, result := range resultsDefault {
		assert.GreaterOrEqual(t, result.Score, float32(0.6))
	}
	for _, result := range resultsHigh {
		assert.GreaterOrEqual(t, result.Score, float32(0.8))
	}
}

func TestMilvusStore_Retrieve_ThresholdVeryHigh(t *testing.T) {
	store, mockClient := setupTestStore()
	ctx := context.Background()

	mockResults := []client.SearchResult{
		{
			ResultCount: 2,
			Scores:      []float32{0.95, 0.85}, // Both above 0.9
			Fields: []entity.Column{
				entity.NewColumnVarChar("id", []string{"id1", "id2"}),
				entity.NewColumnVarChar("content", []string{"c1", "c2"}),
				entity.NewColumnVarChar("memory_type", []string{"semantic", "semantic"}),
			},
		},
	}

	mockClient.SearchFunc = func(ctx context.Context, coll string, parts []string, expr string, out []string, vectors []entity.Vector, vField string, mType entity.MetricType, topK int, sp entity.SearchParam, opts ...client.SearchQueryOptionFunc) ([]client.SearchResult, error) {
		return mockResults, nil
	}

	// Test with very high threshold (0.9)
	results, err := store.Retrieve(ctx, RetrieveOptions{
		Query: "test", UserID: "u1", Threshold: 0.9,
	})
	require.NoError(t, err)

	// All results should meet the high threshold
	for _, result := range results {
		assert.GreaterOrEqual(t, result.Score, float32(0.9),
			"Result score %.4f should be >= 0.9 threshold", result.Score)
	}
}

func TestAdaptiveThresholdElbow(t *testing.T) {
	mkCandidates := func(scores ...float32) []*RetrieveResult {
		out := make([]*RetrieveResult, len(scores))
		for i, s := range scores {
			out[i] = &RetrieveResult{Score: s}
		}
		return out
	}

	t.Run("single candidate returns floor", func(t *testing.T) {
		result := adaptiveThresholdElbow(mkCandidates(0.8), 0.3)
		assert.Equal(t, float32(0.3), result)
	})

	t.Run("empty candidates returns floor", func(t *testing.T) {
		result := adaptiveThresholdElbow([]*RetrieveResult{}, 0.3)
		assert.Equal(t, float32(0.3), result)
	})

	t.Run("clear elbow raises threshold", func(t *testing.T) {
		// Scores: 0.85, 0.80, 0.75, 0.40, 0.35
		// Largest gap: 0.75 - 0.40 = 0.35 (between idx 2 and 3)
		// Adaptive = 0.75 - 0.35/2 = 0.575
		result := adaptiveThresholdElbow(mkCandidates(0.85, 0.80, 0.75, 0.40, 0.35), 0.3)
		assert.InDelta(t, 0.575, float64(result), 0.01)
	})

	t.Run("no significant gap returns floor", func(t *testing.T) {
		// All scores within 0.04 of each other — no gap > 0.05
		result := adaptiveThresholdElbow(mkCandidates(0.50, 0.48, 0.46, 0.44), 0.3)
		assert.Equal(t, float32(0.3), result)
	})

	t.Run("adaptive never goes below floor", func(t *testing.T) {
		// Gap at low scores: 0.30, 0.28, 0.10, 0.05
		// Largest gap: 0.28 - 0.10 = 0.18 (between idx 1 and 2)
		// Adaptive = 0.28 - 0.18/2 = 0.19 — below floor of 0.3
		result := adaptiveThresholdElbow(mkCandidates(0.30, 0.28, 0.10, 0.05), 0.3)
		assert.Equal(t, float32(0.3), result)
	})

	t.Run("gap at the beginning", func(t *testing.T) {
		// Scores: 0.90, 0.50, 0.48, 0.46
		// Largest gap: 0.90 - 0.50 = 0.40 (between idx 0 and 1)
		// Adaptive = 0.90 - 0.40/2 = 0.70
		result := adaptiveThresholdElbow(mkCandidates(0.90, 0.50, 0.48, 0.46), 0.3)
		assert.InDelta(t, 0.70, float64(result), 0.01)
	})

	t.Run("two candidates with gap", func(t *testing.T) {
		// Scores: 0.80, 0.30
		// Gap: 0.50 → adaptive = 0.80 - 0.50/2 = 0.55
		result := adaptiveThresholdElbow(mkCandidates(0.80, 0.30), 0.3)
		assert.InDelta(t, 0.55, float64(result), 0.01)
	})

	t.Run("multiple gaps picks largest", func(t *testing.T) {
		// Scores: 0.90, 0.60, 0.55, 0.50
		// Gaps: 0.30, 0.05, 0.05 — clear winner at idx 1
		// Adaptive = 0.90 - 0.30/2 = 0.75
		result := adaptiveThresholdElbow(mkCandidates(0.90, 0.60, 0.55, 0.50), 0.3)
		assert.InDelta(t, 0.75, float64(result), 0.01)
	})
}

func TestMilvusStore_Retrieve_EmptyResults(t *testing.T) {
	store, mockClient := setupTestStore()
	ctx := context.Background()

	mockClient.SearchFunc = func(ctx context.Context, coll string, parts []string, expr string, out []string, vectors []entity.Vector, vField string, mType entity.MetricType, topK int, sp entity.SearchParam, opts ...client.SearchQueryOptionFunc) ([]client.SearchResult, error) {
		return []client.SearchResult{{ResultCount: 0}}, nil
	}

	results, err := store.Retrieve(ctx, RetrieveOptions{Query: "test", UserID: "u1"})
	require.NoError(t, err)
	assert.Empty(t, results)
}

func TestMilvusStore_RetryLogic_TransientErrors(t *testing.T) {
	store, mockClient := setupTestStore()
	ctx := context.Background()

	mockClient.SearchFunc = func(ctx context.Context, coll string, parts []string, expr string, out []string, vectors []entity.Vector, vField string, mType entity.MetricType, topK int, sp entity.SearchParam, opts ...client.SearchQueryOptionFunc) ([]client.SearchResult, error) {
		return nil, errors.New("connection timeout")
	}

	_, err := store.Retrieve(ctx, RetrieveOptions{Query: "test", UserID: "u1"})
	require.Error(t, err)
	assert.Equal(t, DefaultMaxRetries, mockClient.SearchCallCount)
}

func TestMilvusStore_RetryLogic_ContextCancellation(t *testing.T) {
	store, mockClient := setupTestStore()
	cancelCtx, cancel := context.WithCancel(context.Background())
	cancel() // Cancel immediately

	mockClient.SearchFunc = func(ctx context.Context, coll string, parts []string, expr string, out []string, vectors []entity.Vector, vField string, mType entity.MetricType, topK int, sp entity.SearchParam, opts ...client.SearchQueryOptionFunc) ([]client.SearchResult, error) {
		return nil, errors.New("connection timeout")
	}

	_, err := store.Retrieve(cancelCtx, RetrieveOptions{Query: "test", UserID: "u1"})
	require.Error(t, err)
	assert.ErrorIs(t, err, context.Canceled)
}

func TestIsTransientError(t *testing.T) {
	tests := []struct {
		name      string
		err       error
		transient bool
	}{
		{"connection refused", errors.New("connection refused"), true},
		{"deadline exceeded", errors.New("deadline exceeded"), true},
		{"invalid schema", errors.New("invalid schema"), false},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			result := isTransientError(tt.err)
			assert.Equal(t, tt.transient, result)
		})
	}
}

// ============================================================================
// Write Operations Tests
// ============================================================================

func TestMilvusStore_Store_Success(t *testing.T) {
	store, mockClient := setupTestStore()
	ctx := context.Background()

	var capturedColumns []entity.Column
	mockClient.InsertFunc = func(ctx context.Context, coll string, part string, cols ...entity.Column) (entity.Column, error) {
		capturedColumns = cols
		return nil, nil
	}

	memory := &Memory{
		ID:      "test-mem-1",
		Content: "User's budget is $10,000",
		UserID:  "user-123",
		Type:    MemoryTypeSemantic,
	}

	err := store.Store(ctx, memory)
	require.NoError(t, err)
	assert.Equal(t, 1, mockClient.InsertCallCount)

	// Verify columns were created
	assert.GreaterOrEqual(t, len(capturedColumns), 7, "Expected at least 7 columns for insert")
}

func TestMilvusStore_Store_RetryAfterTransientInsertUsesUpsert(t *testing.T) {
	store, mockClient := setupTestStore()
	store.retryBaseDelay = time.Millisecond

	mockClient.InsertFunc = func(context.Context, string, string, ...entity.Column) (entity.Column, error) {
		return nil, errors.New("context deadline exceeded")
	}
	mockClient.UpsertFunc = func(context.Context, string, string, ...entity.Column) (entity.Column, error) {
		return nil, nil
	}

	err := store.Store(context.Background(), &Memory{
		ID:      "test-mem-retry",
		Content: "User prefers window seats",
		UserID:  "user-123",
		Type:    MemoryTypeSemantic,
	})
	require.NoError(t, err)
	assert.Equal(t, 1, mockClient.InsertCallCount)
	assert.Equal(t, 1, mockClient.UpsertCallCount)
}

func TestMilvusStore_Store_MissingRequiredFields(t *testing.T) {
	store, _ := setupTestStore()
	ctx := context.Background()

	tests := []struct {
		name   string
		memory *Memory
		errMsg string
	}{
		{
			name:   "missing ID",
			memory: &Memory{Content: "test", UserID: "user-1"},
			errMsg: "memory ID is required",
		},
		{
			name:   "missing content",
			memory: &Memory{ID: "id-1", UserID: "user-1"},
			errMsg: "memory content is required",
		},
		{
			name:   "missing user ID",
			memory: &Memory{ID: "id-1", Content: "test"},
			errMsg: "user ID is required",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			err := store.Store(ctx, tt.memory)
			require.Error(t, err)
			assert.Contains(t, err.Error(), tt.errMsg)
		})
	}
}

func TestMilvusStore_Store_DisabledStore(t *testing.T) {
	options := MilvusStoreOptions{Enabled: false}
	store, _ := NewMilvusStore(options)
	ctx := context.Background()

	err := store.Store(ctx, &Memory{ID: "1", Content: "test", UserID: "u1"})
	require.Error(t, err)
	assert.Contains(t, err.Error(), "not enabled")
}

func TestMilvusStore_Get_Success(t *testing.T) {
	store, mockClient := setupTestStore()
	ctx := context.Background()

	// Setup mock to return a memory
	mockClient.QueryFunc = func(ctx context.Context, coll string, parts []string, expr string, out []string, opts ...client.SearchQueryOptionFunc) (client.ResultSet, error) {
		// Verify the expression contains the ID filter
		assert.Contains(t, expr, "id == \"mem-123\"")

		return []entity.Column{
			entity.NewColumnVarChar("id", []string{"mem-123"}),
			entity.NewColumnVarChar("content", []string{"Test content"}),
			entity.NewColumnVarChar("user_id", []string{"user-456"}),
			entity.NewColumnVarChar("memory_type", []string{"semantic"}),
			entity.NewColumnVarChar("metadata", []string{`{"project_id":"proj-1","source":"test"}`}),
			entity.NewColumnInt64("created_at", []int64{1704067200}),
			entity.NewColumnInt64("updated_at", []int64{1704067200}),
		}, nil
	}

	memory, err := store.Get(ctx, "mem-123")
	require.NoError(t, err)
	require.NotNil(t, memory)
	assert.Equal(t, "mem-123", memory.ID)
	assert.Equal(t, "Test content", memory.Content)
	assert.Equal(t, "user-456", memory.UserID)
	assert.Equal(t, MemoryTypeSemantic, memory.Type)
	assert.Equal(t, "proj-1", memory.ProjectID)
	assert.Equal(t, "test", memory.Source)
}

func TestMilvusStore_Get_NotFound(t *testing.T) {
	store, mockClient := setupTestStore()
	ctx := context.Background()

	// Return empty result
	mockClient.QueryFunc = func(ctx context.Context, coll string, parts []string, expr string, out []string, opts ...client.SearchQueryOptionFunc) (client.ResultSet, error) {
		return []entity.Column{}, nil
	}

	memory, err := store.Get(ctx, "non-existent")
	require.Error(t, err)
	assert.Contains(t, err.Error(), "memory not found")
	assert.Nil(t, memory)
}

func TestMilvusStore_Forget_Success(t *testing.T) {
	store, mockClient := setupTestStore()
	ctx := context.Background()

	var capturedExpr string
	mockClient.DeleteFunc = func(ctx context.Context, coll string, part string, expr string) error {
		capturedExpr = expr
		return nil
	}

	err := store.Forget(ctx, "mem-to-delete")
	require.NoError(t, err)
	assert.Equal(t, 1, mockClient.DeleteCallCount)
	assert.Contains(t, capturedExpr, "id == \"mem-to-delete\"")
}

func TestMilvusStore_Forget_MissingID(t *testing.T) {
	store, _ := setupTestStore()
	ctx := context.Background()

	err := store.Forget(ctx, "")
	require.Error(t, err)
	assert.Contains(t, err.Error(), "memory ID is required")
}

func TestMilvusStore_ForgetByScope_UserOnly(t *testing.T) {
	store, mockClient := setupTestStore()
	ctx := context.Background()

	var capturedExpr string
	mockClient.DeleteFunc = func(ctx context.Context, coll string, part string, expr string) error {
		capturedExpr = expr
		return nil
	}

	err := store.ForgetByScope(ctx, MemoryScope{UserID: "user-123"})
	require.NoError(t, err)
	assert.Contains(t, capturedExpr, "user_id == \"user-123\"")
}

func TestMilvusStore_ForgetByScope_WithTypes(t *testing.T) {
	store, mockClient := setupTestStore()
	ctx := context.Background()

	var capturedExpr string
	mockClient.DeleteFunc = func(ctx context.Context, coll string, part string, expr string) error {
		capturedExpr = expr
		return nil
	}

	err := store.ForgetByScope(ctx, MemoryScope{
		UserID: "user-123",
		Types:  []MemoryType{MemoryTypeSemantic, MemoryTypeProcedural},
	})
	require.NoError(t, err)
	assert.Contains(t, capturedExpr, "user_id == \"user-123\"")
	assert.Contains(t, capturedExpr, "memory_type == \"semantic\"")
	assert.Contains(t, capturedExpr, "memory_type == \"procedural\"")
}

func TestMilvusStore_ForgetByScope_MissingUserID(t *testing.T) {
	store, _ := setupTestStore()
	ctx := context.Background()

	err := store.ForgetByScope(ctx, MemoryScope{})
	require.Error(t, err)
	assert.Contains(t, err.Error(), "user ID is required")
}

func TestMilvusStore_ForgetByScope_ProjectID_ReturnsDeleteErrors(t *testing.T) {
	store, mockClient := setupTestStore()
	ctx := context.Background()
	deleteErr := errors.New("permanent test delete error")

	mockClient.QueryFunc = func(
		ctx context.Context,
		coll string,
		parts []string,
		expr string,
		out []string,
		opts ...client.SearchQueryOptionFunc,
	) (client.ResultSet, error) {
		return []entity.Column{
			entity.NewColumnVarChar("id", []string{"mem-1", "mem-2"}),
			entity.NewColumnVarChar("metadata", []string{
				`{"project_id":"p"}`,
				`{"project_id":"p"}`,
			}),
		}, nil
	}

	attemptedIDs := make(map[string]bool)

	mockClient.DeleteFunc = func(
		ctx context.Context,
		coll string,
		part string,
		expr string,
	) error {
		switch expr {
		case `id == "mem-1"`:
			attemptedIDs["mem-1"] = true
			return deleteErr
		case `id == "mem-2"`:
			attemptedIDs["mem-2"] = true
			return nil
		default:
			return fmt.Errorf("unexpected delete expression: %s", expr)
		}
	}

	err := store.ForgetByScope(ctx, MemoryScope{
		UserID:    "u",
		ProjectID: "p",
	})

	require.Error(t, err, "ForgetByScope must report individual deletion failures")
	assert.ErrorIs(t, err, deleteErr)
	assert.True(t, attemptedIDs["mem-1"], "must attempt the failing deletion")
	assert.True(t, attemptedIDs["mem-2"], "must continue to the next deletion")
}

func TestMilvusStore_Update_Success(t *testing.T) {
	store, mockClient := setupTestStore()
	ctx := context.Background()

	// Setup mock for Get (Query) - returns existing memory with embedding
	mockClient.QueryFunc = func(ctx context.Context, coll string, parts []string, expr string, out []string, opts ...client.SearchQueryOptionFunc) (client.ResultSet, error) {
		embedding := make([]float32, 384)
		embedding[0] = 0.1
		return []entity.Column{
			entity.NewColumnVarChar("id", []string{"mem-123"}),
			entity.NewColumnVarChar("content", []string{"Old content"}),
			entity.NewColumnVarChar("user_id", []string{"user-456"}),
			entity.NewColumnVarChar("memory_type", []string{"semantic"}),
			entity.NewColumnVarChar("metadata", []string{`{}`}),
			entity.NewColumnInt64("created_at", []int64{1704067200}),
			entity.NewColumnInt64("updated_at", []int64{1704067200}),
			entity.NewColumnFloatVector("embedding", 384, [][]float32{embedding}),
		}, nil
	}

	// Setup mock for Upsert (Update now uses atomic Upsert instead of Delete+Insert)
	mockClient.UpsertFunc = func(ctx context.Context, coll string, part string, cols ...entity.Column) (entity.Column, error) {
		return nil, nil
	}

	updatedMemory := &Memory{
		ID:      "mem-123",
		Content: "Updated content with new budget $15,000",
		UserID:  "user-456",
		Type:    MemoryTypeSemantic,
	}

	err := store.Update(ctx, "mem-123", updatedMemory)
	require.NoError(t, err)
	assert.Equal(t, 1, mockClient.UpsertCallCount, "Update should call Upsert once")
	assert.Equal(t, 0, mockClient.DeleteCallCount, "Update should not call Delete (uses Upsert)")
	assert.Equal(t, 0, mockClient.InsertCallCount, "Update should not call Insert (uses Upsert)")
}

func TestMilvusStore_Update_NotFound(t *testing.T) {
	store, mockClient := setupTestStore()
	ctx := context.Background()

	// Return empty result for Get
	mockClient.QueryFunc = func(ctx context.Context, coll string, parts []string, expr string, out []string, opts ...client.SearchQueryOptionFunc) (client.ResultSet, error) {
		return []entity.Column{}, nil
	}
	mockClient.UpsertFunc = func(context.Context, string, string, ...entity.Column) (entity.Column, error) {
		return nil, nil
	}

	err := store.Update(ctx, "non-existent", &Memory{
		Content:   "New content",
		UserID:    "user-123",
		Type:      MemoryTypeSemantic,
		CreatedAt: time.Unix(1704067200, 0),
		Embedding: memoryUpdateTestVector(1),
	})
	assert.ErrorContains(t, err, "memory not found")
	assert.Equal(t, 1, mockClient.QueryCallCount)
	assert.Zero(t, mockClient.UpsertCallCount, "Update must not create a missing memory")
	assert.Empty(t, mockClient.updateClaims[testUpdateClaimsCollection])
}

func memoryUpdateTestRow(id string) client.ResultSet {
	mem := &Memory{ID: id, UserID: "owner", Content: "original"}
	return newMemoryRowColumns(mem, memoryUpdateTestVector(1), "{}").insertArgs()
}

func TestMilvusStore_SessionReadsIncludeSingleAttemptUpdates(t *testing.T) {
	store, mock := setupTestStore()
	checkRead := func(opts []client.SearchQueryOptionFunc) {
		t.Helper()
		session := &client.SearchQueryOption{ConsistencyLevel: entity.ClSession}
		bounded := &client.SearchQueryOption{ConsistencyLevel: entity.ClBounded}
		for _, opt := range opts {
			opt(session)
			opt(bounded)
		}
		assert.Equal(t, entity.ClStrong, session.ConsistencyLevel)
		assert.Equal(t, entity.ClBounded, bounded.ConsistencyLevel)
	}
	mock.QueryFunc = func(_ context.Context, _ string, _ []string, _ string, _ []string, opts ...client.SearchQueryOptionFunc) (client.ResultSet, error) {
		checkRead(opts)
		return memoryUpdateTestRow("row"), nil
	}
	mock.SearchFunc = func(_ context.Context, _ string, _ []string, _ string, _ []string, _ []entity.Vector, _ string, _ entity.MetricType, _ int, _ entity.SearchParam, opts ...client.SearchQueryOptionFunc) ([]client.SearchResult, error) {
		checkRead(opts)
		return []client.SearchResult{{ResultCount: 0}}, nil
	}
	ctx := t.Context()
	_, err := store.Get(ctx, "row")
	require.NoError(t, err)
	_, err = store.List(ctx, ListOptions{UserID: "owner"})
	require.NoError(t, err)
	_, err = store.Retrieve(ctx, RetrieveOptions{UserID: "owner", Query: "original"})
	require.NoError(t, err)
	require.NoError(t, store.ForgetByScope(ctx, MemoryScope{UserID: "owner", ProjectID: "project"}))
}

func TestMilvusStore_UpdatePinsAliasUntilNextUpdate(t *testing.T) {
	store, mock := setupTestStore()
	target := &entity.Collection{ID: 42, Name: "blue"}
	mock.DescribeCollectionFunc = func(_ context.Context, name string) (*entity.Collection, error) {
		require.Equal(t, "test_memories", name)
		return target, nil
	}
	// The alias moves after the read. A writer on the new collection already
	// owns this ID, but it must not interfere with the in-flight update.
	mock.updateClaims["sr_memory_updates_43"] = map[string]string{"other": "row"}
	var reads, writes []string
	mock.QueryFunc = func(_ context.Context, name string, _ []string, _ string, _ []string, _ ...client.SearchQueryOptionFunc) (client.ResultSet, error) {
		reads = append(reads, name)
		target = &entity.Collection{ID: 43, Name: "green"}
		return memoryUpdateTestRow("row"), nil
	}
	mock.UpsertFunc = func(_ context.Context, name, _ string, _ ...entity.Column) (entity.Column, error) {
		writes = append(writes, name)
		return nil, nil
	}
	require.NoError(t, store.Update(t.Context(), "row", &Memory{Source: "first"}))
	patch := &Memory{ProjectID: "second"}
	err := store.Update(t.Context(), "row", patch)
	assert.ErrorIs(t, err, ErrMemoryUpdateConflict)
	assert.Equal(t, &Memory{ProjectID: "second"}, patch)
	assert.Equal(t, []string{"blue"}, reads)
	assert.Equal(t, []string{"blue"}, writes)
	require.Empty(t, mock.updateClaims[testUpdateClaimsCollection])
	require.Equal(t, map[string]string{"other": "row"}, mock.updateClaims["sr_memory_updates_43"])

	delete(mock.updateClaims["sr_memory_updates_43"], "other")
	require.NoError(t, store.Update(t.Context(), "row", patch))
	require.Equal(t, []string{"blue", "green"}, reads)
	require.Equal(t, []string{"blue", "green"}, writes)
}

func TestMilvusStore_UpdateReleasesOnlyItsOwnClaim(t *testing.T) {
	store, mock := setupTestStore()
	claims := mock.updateClaims[testUpdateClaimsCollection]
	claims["other-writer"] = "busy"
	err := store.Update(t.Context(), "busy", &Memory{Source: "new"})
	require.ErrorIs(t, err, ErrMemoryUpdateConflict)
	require.Zero(t, mock.QueryCallCount, "conflicting update must stop before reading the memory")
	require.Equal(t, map[string]string{"other-writer": "busy"}, claims)

	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	mock.QueryFunc = func(context.Context, string, []string, string, []string, ...client.SearchQueryOptionFunc) (client.ResultSet, error) {
		cancel()
		return nil, ctx.Err()
	}
	err = store.Update(ctx, "different-id", &Memory{Source: "new"})
	require.ErrorIs(t, err, context.Canceled)
	require.Equal(t, map[string]string{"other-writer": "busy"}, claims)
	require.Zero(t, mock.UpsertCallCount)
}

func TestMilvusStore_UnconfirmedUpsertBlocksNextWriter(t *testing.T) {
	for _, writeErr := range []error{context.DeadlineExceeded, io.ErrUnexpectedEOF} {
		t.Run(writeErr.Error(), func(t *testing.T) {
			store, mock := setupTestStore()
			mock.QueryFunc = func(context.Context, string, []string, string, []string, ...client.SearchQueryOptionFunc) (client.ResultSet, error) {
				return memoryUpdateTestRow("pending"), nil
			}
			mock.updateTransportErr = writeErr
			patch := &Memory{Source: "new"}
			err := store.Update(t.Context(), "pending", patch)
			require.ErrorIs(t, err, writeErr)
			require.ErrorIs(t, err, errMilvusUpdateUnconfirmed)
			require.Equal(t, &Memory{Source: "new"}, patch)
			require.Len(t, mock.updateClaims[testUpdateClaimsCollection], 1)
			err = store.Update(t.Context(), "pending", &Memory{ProjectID: "another"})
			require.ErrorIs(t, err, ErrMemoryUpdateConflict)
			require.Equal(t, 1, mock.UpsertCallCount)
		})
	}
}

func TestMilvusStore_UpdateRejectsRetryingClient(t *testing.T) {
	store, mock := setupTestStore()
	// A decorator exposing only the SDK's high-level Upsert can silently
	// retry an ambiguous write. Do not fall back to it for an update.
	store.client = struct{ client.Client }{mock}
	mock.QueryFunc = func(context.Context, string, []string, string, []string, ...client.SearchQueryOptionFunc) (client.ResultSet, error) {
		return memoryUpdateTestRow("row"), nil
	}
	err := store.Update(t.Context(), "row", &Memory{Source: "new"})
	require.ErrorContains(t, err, "single-attempt")
	require.Zero(t, mock.UpsertCallCount)
	require.Empty(t, mock.updateClaims[testUpdateClaimsCollection])
}

// ============================================================================
// Schema Tests
// ============================================================================

func TestMilvusStore_ExistingCollectionDimension(t *testing.T) {
	embeddingConfig := EmbeddingConfig{Provider: memoryTestEmbeddingProvider()}
	expected := embeddingConfig.Provider.Dimension()
	for _, stored := range []int{expected, expected * 2} {
		t.Run(fmt.Sprintf("stored_%d", stored), func(t *testing.T) {
			mockClient := &MockMilvusClient{DescribeCollectionFunc: func(_ context.Context, collection string) (*entity.Collection, error) {
				return &entity.Collection{Schema: memoryCollectionSchema(collection, stored)}, nil
			}}
			store, err := NewMilvusStore(MilvusStoreOptions{
				Client:          mockClient,
				CollectionName:  "test_memories",
				Enabled:         true,
				EmbeddingConfig: &embeddingConfig,
			})
			if stored == expected {
				require.NoError(t, err)
				require.NotNil(t, store)
				assert.Equal(t, 1, mockClient.LoadCollectionCallCount)
			} else {
				assert.ErrorContains(t, err, fmt.Sprintf(`collection "test_memories" vector field "embedding" has dimension %d, expected %d`, stored, expected))
				assert.Nil(t, store)
				assert.Zero(t, mockClient.LoadCollectionCallCount)
			}
			assert.Nil(t, mockClient.CapturedSchema, "existing collections must not be recreated")
		})
	}
}

func TestMilvusStore_Schema_UserIDPartitionKey(t *testing.T) {
	mockClient := &MockMilvusClient{}

	// Return false for HasCollection to trigger schema creation
	mockClient.HasCollectionFunc = func(ctx context.Context, coll string) (bool, error) {
		return false, nil
	}

	testEmbeddingConfig := EmbeddingConfig{
		Provider:   memoryTestEmbeddingProvider(),
		Deployment: "qwen3-embedding",
	}

	config := DefaultMemoryConfig()
	config.Milvus.Dimension = 384

	options := MilvusStoreOptions{
		Client:          mockClient,
		CollectionName:  "test_partition_key",
		Config:          config,
		Enabled:         true,
		EmbeddingConfig: &testEmbeddingConfig,
	}

	_, err := NewMilvusStore(options)
	require.NoError(t, err)

	// Verify schema was captured
	require.NotNil(t, mockClient.CapturedSchema, "Schema should be captured during collection creation")

	// Find the user_id field and verify IsPartitionKey
	var userIDField *entity.Field
	for _, field := range mockClient.CapturedSchema.Fields {
		if field.Name == "user_id" {
			userIDField = field
			break
		}
	}

	require.NotNil(t, userIDField, "user_id field should exist in schema")
	assert.True(t, userIDField.IsPartitionKey, "user_id field should have IsPartitionKey=true for efficient per-user queries")
}

// ============================================================================
// Hybrid Search Tests
// ============================================================================

func TestMilvusStore_Retrieve_HybridRerank(t *testing.T) {
	store, mockClient := setupTestStore()
	ctx := context.Background()

	// Candidate A: high vector score but content doesn't contain query terms.
	// Candidate B: slightly lower vector score but content contains exact query terms.
	// With hybrid search, B should be boosted above A.
	mockResults := []client.SearchResult{
		{
			ResultCount: 2,
			Scores:      []float32{0.90, 0.85},
			Fields: []entity.Column{
				entity.NewColumnVarChar("id", []string{"id_generic", "id_keyword"}),
				entity.NewColumnVarChar("content", []string{
					"The project timeline was discussed in the last meeting and deadlines were set",
					"Portland charity race is scheduled for March 15th with a $5000 budget",
				}),
				entity.NewColumnVarChar("memory_type", []string{"episodic", "episodic"}),
				entity.NewColumnVarChar("metadata", []string{"{}", "{}"}),
			},
		},
	}

	mockClient.SearchFunc = func(ctx context.Context, coll string, parts []string, expr string, out []string, vectors []entity.Vector, vField string, mType entity.MetricType, topK int, sp entity.SearchParam, opts ...client.SearchQueryOptionFunc) ([]client.SearchResult, error) {
		return mockResults, nil
	}

	// Vector-only retrieval: id_generic should rank first (0.90 > 0.85).
	vectorResults, err := store.Retrieve(ctx, RetrieveOptions{
		Query:        "Portland charity race",
		UserID:       "u1",
		Limit:        10,
		Threshold:    0.5,
		HybridSearch: false,
	})
	require.NoError(t, err)
	require.Len(t, vectorResults, 2)
	assert.Equal(t, "id_generic", vectorResults[0].Memory.ID,
		"Without hybrid, higher vector score should rank first")

	// Hybrid retrieval: id_keyword should rank first because BM25 + n-gram
	// boost exact "Portland", "charity", "race" terms.
	hybridResults, err := store.Retrieve(ctx, RetrieveOptions{
		Query:        "Portland charity race",
		UserID:       "u1",
		Limit:        10,
		Threshold:    0.1,
		HybridSearch: true,
		HybridMode:   "weighted",
	})
	require.NoError(t, err)
	require.Len(t, hybridResults, 2)
	assert.Equal(t, "id_keyword", hybridResults[0].Memory.ID,
		"With hybrid, exact keyword match should rank first")
}

func TestMilvusStore_Retrieve_HybridExpandsTopK(t *testing.T) {
	store, mockClient := setupTestStore()
	ctx := context.Background()

	var capturedTopK int
	mockClient.SearchFunc = func(ctx context.Context, coll string, parts []string, expr string, out []string, vectors []entity.Vector, vField string, mType entity.MetricType, topK int, sp entity.SearchParam, opts ...client.SearchQueryOptionFunc) ([]client.SearchResult, error) {
		capturedTopK = topK
		return []client.SearchResult{{ResultCount: 0}}, nil
	}

	// With hybrid off: limit=5 -> topK = max(5*4, 20) = 20
	_, _ = store.Retrieve(ctx, RetrieveOptions{
		Query: "test", UserID: "u1", Limit: 5, HybridSearch: false,
	})
	assert.Equal(t, 20, capturedTopK, "Non-hybrid should use 4x multiplier (min 20)")

	// With hybrid on: limit=5 -> topK = max(5*8, 20) = 40
	_, _ = store.Retrieve(ctx, RetrieveOptions{
		Query: "test", UserID: "u1", Limit: 5, HybridSearch: true,
	})
	assert.Equal(t, 40, capturedTopK, "Hybrid should use 8x multiplier for broader candidate pool")
}

func TestMilvusStore_Retrieve_ProjectScopeWidensPastLegacyCandidates(t *testing.T) {
	const legacyCount = 50

	tests := []struct {
		name      string
		opts      RetrieveOptions
		wantTopKs []int
		wantEfs   []int
	}{
		{
			name:      "vector",
			opts:      RetrieveOptions{HybridSearch: false},
			wantTopKs: []int{20, 40, 80},
			wantEfs:   []int{64, 64, 81},
		},
		{
			name:      "hybrid",
			opts:      RetrieveOptions{HybridSearch: true, HybridMode: "weighted"},
			wantTopKs: []int{40, 80},
			wantEfs:   []int{64, 81},
		},
		{
			name:      "adaptive",
			opts:      RetrieveOptions{AdaptiveThreshold: true},
			wantTopKs: []int{20, 40, 80},
			wantEfs:   []int{64, 64, 81},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			store, mockClient := setupTestStore()
			var gotTopKs []int
			var gotEfs []int
			mockClient.SearchFunc = func(_ context.Context, _ string, _ []string, expr string, _ []string, _ []entity.Vector, _ string, _ entity.MetricType, topK int, sp entity.SearchParam, _ ...client.SearchQueryOptionFunc) ([]client.SearchResult, error) {
				gotTopKs = append(gotTopKs, topK)
				gotEfs = append(gotEfs, sp.Params()["ef"].(int))
				assert.Contains(t, expr, `project_id == "default"`)

				count := min(topK, legacyCount+1)
				ids := make([]string, count)
				contents := make([]string, count)
				types := make([]string, count)
				metadata := make([]string, count)
				scores := make([]float32, count)
				for i := range ids {
					ids[i], contents[i], types[i] = "legacy", "legacy unscoped memory", string(MemoryTypeSemantic)
					metadata[i], scores[i] = `{"project_id":""}`, 0.99
				}
				if count == legacyCount+1 {
					ids[legacyCount], contents[legacyCount], types[legacyCount] = "named-default", "explicit default memory", string(MemoryTypeSemantic)
					metadata[legacyCount], scores[legacyCount] = `{"project_id":"default"}`, 0.80
				}
				return []client.SearchResult{{
					ResultCount: count,
					Scores:      scores,
					Fields: []entity.Column{
						entity.NewColumnVarChar("id", ids),
						entity.NewColumnVarChar("content", contents),
						entity.NewColumnVarChar("memory_type", types),
						entity.NewColumnVarChar("metadata", metadata),
					},
				}}, nil
			}

			opts := tt.opts
			opts.Query, opts.UserID, opts.ProjectID, opts.Limit, opts.Threshold = "project facts", "alice", "default", 5, 0.1
			results, err := store.Retrieve(context.Background(), opts)

			require.NoError(t, err)
			require.Len(t, results, 1)
			assert.Equal(t, "named-default", results[0].Memory.ID)
			assert.Equal(t, tt.wantTopKs, gotTopKs)
			assert.Equal(t, tt.wantEfs, gotEfs)
		})
	}
}

// A memory source's min_similarity is any cosine: a bound of zero or less
// applies as written, and only an unset one takes the store's
// default_similarity_threshold.
func TestMilvusStore_Retrieve_KeepsANonPositiveMinSimilarity(t *testing.T) {
	store, mockClient := setupTestStore()
	mockClient.SearchFunc = func(context.Context, string, []string, string, []string, []entity.Vector, string, entity.MetricType, int, entity.SearchParam, ...client.SearchQueryOptionFunc) ([]client.SearchResult, error) {
		return []client.SearchResult{{
			ResultCount: 3,
			Scores:      []float32{0.85, 0.3, -0.1},
			Fields: []entity.Column{
				entity.NewColumnVarChar("id", []string{"id1", "id2", "id3"}),
				entity.NewColumnVarChar("content", []string{"c1", "c2", "c3"}),
				entity.NewColumnVarChar("memory_type", []string{"semantic", "semantic", "semantic"}),
			},
		}}, nil
	}
	for _, tt := range []struct {
		name string
		opts RetrieveOptions
		want int
	}{
		{name: "zero", opts: RetrieveOptions{Threshold: 0, ThresholdSet: true}, want: 2},
		{name: "negative", opts: RetrieveOptions{Threshold: -0.2, ThresholdSet: true}, want: 3},
		{name: "unset", opts: RetrieveOptions{}, want: 1},
	} {
		tt.opts.Query, tt.opts.UserID = "test", "u1"
		results, err := store.Retrieve(context.Background(), tt.opts)
		require.NoError(t, err)
		assert.Len(t, results, tt.want, tt.name)
	}
}

func TestMilvusRRFSimilarityFloor(t *testing.T) {
	store, _ := setupTestStore()
	sr := client.SearchResult{
		ResultCount: 2, Scores: []float32{1, 0.1},
		Fields: []entity.Column{
			entity.NewColumnVarChar("id", []string{"a", "b"}),
			entity.NewColumnVarChar("content", []string{"project budget", "rain tomorrow"}),
			entity.NewColumnVarChar("memory_type", []string{"semantic", "semantic"}),
		},
	}
	opts := RetrieveOptions{Query: "project budget", HybridSearch: true, HybridMode: "rrf"}
	got := store.finalizeRetrieveResults(sr, opts, 2, 0.7)
	require.Len(t, got, 1)
	require.Equal(t, "a", got[0].Memory.ID)
}
