package cache

import (
	"context"
	"fmt"
	"testing"

	"github.com/milvus-io/milvus-sdk-go/v2/client"
	"github.com/milvus-io/milvus-sdk-go/v2/entity"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/embedding"
)

type pendingResponseMilvusClient struct {
	client.Client
	result client.ResultSet
	stored map[string]string
}

func (c *pendingResponseMilvusClient) Query(context.Context, string, []string, string, []string, ...client.SearchQueryOptionFunc) (client.ResultSet, error) {
	return c.result, nil
}

func (c *pendingResponseMilvusClient) Upsert(_ context.Context, _ string, _ string, columns ...entity.Column) (entity.Column, error) {
	c.stored = make(map[string]string)
	for _, column := range columns {
		if text, ok := column.(*entity.ColumnVarChar); ok {
			c.stored[column.Name()] = text.Data()[0]
		}
	}
	return entity.NewColumnVarChar("id", []string{c.stored["id"]}), nil
}

func (*pendingResponseMilvusClient) Flush(context.Context, string, bool, ...client.FlushOption) error {
	return nil
}

func TestMilvusUpdateWithResponseUsesColumnNames(t *testing.T) {
	const id = "0123456789abcdef0123456789abcdef"
	for _, tc := range []struct {
		name  string
		query string
		order []string
	}{
		{"primary key first", "explain this checksum", []string{"id", "model", "query", "request_body"}},
		{"data columns reordered", "explain this checksum", []string{"request_body", "query", "id", "model"}},
		{"hex query before primary key", "abcdef0123456789abcdef0123456789", []string{"model", "query", "request_body", "id"}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			requestBody := fmt.Sprintf(`{"model":"test-model","messages":[{"role":"user","content":%q}]}`, tc.query)
			fields := map[string]string{"id": id, "model": "test-model", "query": tc.query, "request_body": requestBody}
			fake := &pendingResponseMilvusClient{}
			for _, name := range tc.order {
				fake.result = append(fake.result, entity.NewColumnVarChar(name, []string{fields[name]}))
			}
			provider, err := embedding.NewFuncProvider("test", 384, func(_ context.Context, text string) ([]float32, error) {
				assert.Equal(t, tc.query, text)
				vector := make([]float32, 384)
				vector[0] = 1
				return vector, nil
			})
			require.NoError(t, err)
			cache := &MilvusCache{enabled: true, client: fake, collectionName: "responses", config: milvusCacheTestConfig("Strong"), embeddingProvider: provider}

			require.NoError(t, cache.UpdateWithResponse("request-1", []byte("answer"), 60))
			for name, value := range fields {
				assert.Equal(t, value, fake.stored[name], name)
			}
			assert.Equal(t, "request-1", fake.stored["request_id"])
			assert.Equal(t, "answer", fake.stored["response_body"])
		})
	}
}
