/*
Copyright 2025 vLLM Semantic Router.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
*/

package vectorstore

import (
	"context"
	"fmt"
	"strings"

	"github.com/milvus-io/milvus-sdk-go/v2/client"
	"github.com/milvus-io/milvus-sdk-go/v2/entity"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/logging"
)

// milvusMetricMismatch is the text Milvus puts in the error of a search whose
// metric differs from the index's. The SDK exposes no typed error for it.
const milvusMetricMismatch = "metric type not match"

// searchWithIndexMetric runs search with the metric the collection's index was
// built with, which Milvus requires. When Milvus reports a mismatch, the index
// was rebuilt since the metric was cached, so it is read again and the search
// retried once.
func (m *MilvusBackend) searchWithIndexMetric(
	ctx context.Context, colName string,
	search func(entity.MetricType) ([]client.SearchResult, error),
) ([]client.SearchResult, error) {
	metric, err := m.indexMetric(ctx, colName)
	if err != nil {
		return nil, err
	}
	results, searchErr := search(metric)
	if searchErr == nil || !strings.Contains(searchErr.Error(), milvusMetricMismatch) {
		return results, searchErr
	}

	// Only drop the metric that failed: another search may have refreshed it.
	m.indexMetrics.CompareAndDelete(colName, metric)
	refreshed, err := m.indexMetric(ctx, colName)
	if err != nil {
		return nil, err
	}
	if refreshed == metric {
		return nil, searchErr
	}
	return search(refreshed)
}

// indexMetric returns the metric of a collection's embedding index, asking
// Milvus only the first time. Failures are not cached.
func (m *MilvusBackend) indexMetric(ctx context.Context, colName string) (entity.MetricType, error) {
	if cached, ok := m.indexMetrics.Load(colName); ok {
		return cached.(entity.MetricType), nil
	}

	indexes, err := m.client.DescribeIndex(ctx, colName, "embedding")
	if err != nil {
		return "", fmt.Errorf("failed to read the embedding index: %w", err)
	}
	metric, err := supportedIndexMetric(indexes)
	if err != nil {
		return "", err
	}

	// Concurrent first searches all get here; only the one that stores warns.
	if _, loaded := m.indexMetrics.LoadOrStore(colName, metric); !loaded && metric == entity.IP {
		logging.Warnf("Milvus collection %s has an inner product (IP) index: scores and similarity thresholds "+
			"are only correct for unit-length embeddings. Rebuild its index with COSINE; "+
			"see \"Rebuild a vector store index with cosine\" in the Milvus installation guide.", colName)
	}
	return metric, nil
}

// supportedIndexMetric accepts COSINE, and IP for collections created before
// this backend used COSINE. Both score higher for closer vectors; any other
// metric could not be compared with a similarity threshold.
func supportedIndexMetric(indexes []entity.Index) (entity.MetricType, error) {
	if len(indexes) == 0 {
		return "", fmt.Errorf("the embedding field has no index")
	}
	metric := entity.MetricType(indexes[0].Params()["metric_type"])
	if metric != entity.COSINE && metric != entity.IP {
		return "", fmt.Errorf("unsupported embedding index metric %q, expected COSINE or IP", metric)
	}
	return metric, nil
}
