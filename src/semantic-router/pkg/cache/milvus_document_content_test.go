package cache

import (
	"context"
	"testing"

	"github.com/milvus-io/milvus-sdk-go/v2/client"
	"github.com/milvus-io/milvus-sdk-go/v2/entity"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestSearchDocumentsReadsConfiguredContentField(t *testing.T) {
	for _, tc := range []struct {
		name    string
		field   string
		content string
		columns client.ResultSet
	}{
		{
			name:    "ordinary document",
			field:   "content",
			content: "Restart the service after updating its configuration.",
			columns: client.ResultSet{
				entity.NewColumnVarChar("content", []string{"Restart the service after updating its configuration."}),
			},
		},
		{
			name:    "string primary key before content",
			field:   "content",
			content: "Restart the service after updating its configuration.",
			columns: client.ResultSet{
				entity.NewColumnVarChar("id", []string{"document-1"}),
				entity.NewColumnVarChar("content", []string{"Restart the service after updating its configuration."}),
			},
		},
		{
			name:    "hexadecimal content",
			field:   "content",
			content: "abcdef0123456789abcdef0123456789",
			columns: client.ResultSet{
				entity.NewColumnVarChar("content", []string{"abcdef0123456789abcdef0123456789"}),
			},
		},
		{
			name:    "custom content field",
			field:   "body",
			content: "The model endpoint accepts streaming requests.",
			columns: client.ResultSet{
				entity.NewColumnVarChar("id", []string{"document-2"}),
				entity.NewColumnVarChar("body", []string{"The model endpoint accepts streaming requests."}),
			},
		},
		{
			name:  "missing content does not become a document ID",
			field: "content",
			columns: client.ResultSet{
				entity.NewColumnVarChar("id", []string{"document-3"}),
			},
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			cache, _ := milvusCacheWithFakeSearch("IP", []client.SearchResult{{
				ResultCount: 1,
				Scores:      []float32{0.9},
				Fields:      tc.columns,
			}})
			contents, scores, err := cache.SearchDocuments(context.Background(), "knowledge", []float32{0.1}, 0.5, 5, "", tc.field, "", "", 0)
			require.NoError(t, err)
			if tc.content == "" {
				assert.Empty(t, contents)
				assert.Empty(t, scores)
				return
			}
			assert.Equal(t, []string{tc.content}, contents)
			assert.Equal(t, []float32{0.9}, scores)
		})
	}
}
