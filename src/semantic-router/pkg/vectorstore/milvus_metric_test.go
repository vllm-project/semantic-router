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
	"errors"
	"sync"
	"testing"

	"github.com/milvus-io/milvus-sdk-go/v2/client"
	"github.com/milvus-io/milvus-sdk-go/v2/entity"
	"github.com/stretchr/testify/require"
	"go.uber.org/zap"
	"go.uber.org/zap/zaptest/observer"
)

// fakeMilvusIndexClient serves one collection whose index uses metric; the
// embedded nil interface covers the calls these tests do not make.
type fakeMilvusIndexClient struct {
	client.Client
	mu          sync.Mutex
	metric      entity.MetricType
	describeErr error
	searchErr   error
	describes   int
	searched    []entity.MetricType
}

func (f *fakeMilvusIndexClient) DescribeIndex(context.Context, string, string, ...client.IndexOption) ([]entity.Index, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.describes++
	if f.describeErr != nil {
		return nil, f.describeErr
	}
	return []entity.Index{indexWithMetric(string(f.metric))}, nil
}

func (f *fakeMilvusIndexClient) Search(_ context.Context, _ string, _ []string, _ string, _ []string, _ []entity.Vector, _ string, metric entity.MetricType, _ int, _ entity.SearchParam, _ ...client.SearchQueryOptionFunc) ([]client.SearchResult, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.searched = append(f.searched, metric)
	if f.searchErr != nil {
		return nil, f.searchErr
	}
	if metric != f.metric {
		return nil, errors.New("fail to search: metric type not match: expected=" + string(f.metric) + ", actual=" + string(metric))
	}
	return nil, nil
}

func (f *fakeMilvusIndexClient) DropCollection(context.Context, string, ...client.DropCollectionOption) error {
	return nil
}

func indexWithMetric(metric string) entity.Index {
	return entity.NewGenericIndex("embedding", entity.HNSW, map[string]string{"metric_type": metric})
}

func milvusBackendWithIndex(metric entity.MetricType) (*MilvusBackend, *fakeMilvusIndexClient) {
	fake := &fakeMilvusIndexClient{metric: metric}
	return &MilvusBackend{client: fake, collectionPrefix: "vsr_vs_", searchEf: 64}, fake
}

func searchOnce(backend *MilvusBackend) error {
	_, err := backend.Search(context.Background(), "store", []float32{1, 0, 0}, 5, 0.8, nil)
	return err
}

// captureWarnings returns the warnings logged through the global logger.
func captureWarnings(t *testing.T) *observer.ObservedLogs {
	t.Helper()
	core, logs := observer.New(zap.WarnLevel)
	t.Cleanup(zap.ReplaceGlobals(zap.New(core)))
	return logs
}

func TestSupportedIndexMetric(t *testing.T) {
	for _, tc := range []struct {
		name    string
		indexes []entity.Index
		want    entity.MetricType
		wantErr string
	}{
		{name: "cosine", indexes: []entity.Index{indexWithMetric("COSINE")}, want: entity.COSINE},
		{name: "legacy inner product", indexes: []entity.Index{indexWithMetric("IP")}, want: entity.IP},
		{name: "L2", indexes: []entity.Index{indexWithMetric("L2")}, wantErr: `unsupported embedding index metric "L2"`},
		{name: "missing metric", indexes: []entity.Index{entity.NewGenericIndex("embedding", entity.HNSW, nil)}, wantErr: `unsupported embedding index metric ""`},
		{name: "no index", wantErr: "has no index"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			got, err := supportedIndexMetric(tc.indexes)
			if tc.wantErr != "" {
				require.ErrorContains(t, err, tc.wantErr)
				return
			}
			require.NoError(t, err)
			require.Equal(t, tc.want, got)
		})
	}
}

func TestMilvusSearchReadsIndexMetricOnce(t *testing.T) {
	for _, tc := range []struct {
		metric   entity.MetricType
		warnings int
	}{
		{metric: entity.COSINE, warnings: 0},
		{metric: entity.IP, warnings: 1},
	} {
		t.Run(string(tc.metric), func(t *testing.T) {
			logs := captureWarnings(t)
			backend, fake := milvusBackendWithIndex(tc.metric)
			for range 3 {
				require.NoError(t, searchOnce(backend))
			}
			require.Equal(t, 1, fake.describes)
			require.Equal(t, []entity.MetricType{tc.metric, tc.metric, tc.metric}, fake.searched)
			require.Equal(t, tc.warnings, logs.Len())
		})
	}
}

func TestMilvusConcurrentFirstSearchesWarnOnce(t *testing.T) {
	logs := captureWarnings(t)
	backend, _ := milvusBackendWithIndex(entity.IP)
	errs := make([]error, 16)
	var wg sync.WaitGroup
	for i := range errs {
		wg.Go(func() { errs[i] = searchOnce(backend) })
	}
	wg.Wait()
	for _, err := range errs {
		require.NoError(t, err)
	}
	require.Equal(t, 1, logs.Len())
}

func TestMilvusSearchFollowsRebuiltIndex(t *testing.T) {
	backend, fake := milvusBackendWithIndex(entity.IP)
	require.NoError(t, searchOnce(backend))

	fake.metric = entity.COSINE
	require.NoError(t, searchOnce(backend))
	require.NoError(t, searchOnce(backend))
	require.Equal(t, 2, fake.describes)
	require.Equal(t, []entity.MetricType{entity.IP, entity.IP, entity.COSINE, entity.COSINE}, fake.searched)
}

func TestMilvusSearchDoesNotRetryOtherFailures(t *testing.T) {
	for _, tc := range []struct {
		name      string
		err       error
		describes int
	}{
		{name: "unrelated error", err: errors.New("collection not loaded"), describes: 1},
		{name: "mismatch with an unchanged index", err: errors.New("metric type not match"), describes: 2},
	} {
		t.Run(tc.name, func(t *testing.T) {
			backend, fake := milvusBackendWithIndex(entity.COSINE)
			fake.searchErr = tc.err
			require.ErrorIs(t, searchOnce(backend), tc.err)
			require.Len(t, fake.searched, 1)
			require.Equal(t, tc.describes, fake.describes)
		})
	}
}

func TestMilvusSearchFailsWhenMetricIsUnknown(t *testing.T) {
	t.Run("unreadable index is read again", func(t *testing.T) {
		backend, fake := milvusBackendWithIndex(entity.COSINE)
		fake.describeErr = errors.New("milvus unavailable")
		require.ErrorIs(t, searchOnce(backend), fake.describeErr)
		require.Empty(t, fake.searched)

		fake.describeErr = nil
		require.NoError(t, searchOnce(backend))
		require.Equal(t, 2, fake.describes)
	})

	t.Run("L2 index", func(t *testing.T) {
		backend, fake := milvusBackendWithIndex(entity.L2)
		require.ErrorContains(t, searchOnce(backend), `vsr_vs_store: unsupported embedding index metric "L2"`)
		require.Empty(t, fake.searched)
	})
}

func TestMilvusDeleteCollectionForgetsMetric(t *testing.T) {
	backend, fake := milvusBackendWithIndex(entity.IP)
	require.NoError(t, searchOnce(backend))
	require.NoError(t, backend.DeleteCollection(context.Background(), "store"))

	fake.metric = entity.COSINE
	require.NoError(t, searchOnce(backend))
	require.Equal(t, []entity.MetricType{entity.IP, entity.COSINE}, fake.searched)
}
