package cache

import (
	"context"
	"reflect"
	"testing"

	"github.com/qdrant/go-client/qdrant"
)

func TestSearchCollectionKeepsScoresAlignedWithContent(t *testing.T) {
	cache := &QdrantCache{
		enabled: true,
		searchFn: func(
			_ context.Context,
			_ *qdrant.QueryPoints,
		) ([]*qdrant.ScoredPoint, error) {
			return []*qdrant.ScoredPoint{
				{
					Score:   0.95,
					Payload: qdrant.NewValueMap(map[string]any{}),
				},
				{
					Score: 0.88,
					Payload: qdrant.NewValueMap(map[string]any{
						"content": "Relevant document",
					}),
				},
			}, nil
		},
	}

	texts, scores, err := cache.SearchCollection(
		context.Background(),
		"documents",
		[]float32{0.1, 0.2},
		0.7,
		5,
		"content",
	)
	if err != nil {
		t.Fatalf("SearchCollection() error = %v", err)
	}

	wantTexts := []string{"Relevant document"}
	if !reflect.DeepEqual(texts, wantTexts) {
		t.Errorf("texts = %v, want %v", texts, wantTexts)
	}

	wantScores := []float32{0.88}
	if !reflect.DeepEqual(scores, wantScores) {
		t.Errorf("scores = %v, want %v", scores, wantScores)
	}
}

func TestSearchCollectionKeepsScoresAlignedAcrossMultipleResults(t *testing.T) {
	cache := &QdrantCache{
		enabled: true,
		searchFn: func(
			_ context.Context,
			_ *qdrant.QueryPoints,
		) ([]*qdrant.ScoredPoint, error) {
			return []*qdrant.ScoredPoint{
				{
					Score: 0.95,
					Payload: qdrant.NewValueMap(map[string]any{
						"content": "Document A",
					}),
				},
				{
					Score: 0.90,
					Payload: qdrant.NewValueMap(map[string]any{
						"content": "",
					}),
				},
				{
					Score:   0.88,
					Payload: qdrant.NewValueMap(map[string]any{}),
				},
				{
					Score: 0.85,
					Payload: qdrant.NewValueMap(map[string]any{
						"content": "Document C",
					}),
				},
			}, nil
		},
	}

	texts, scores, err := cache.SearchCollection(
		context.Background(),
		"documents",
		[]float32{0.1, 0.2},
		0.7,
		5,
		"content",
	)
	if err != nil {
		t.Fatalf("SearchCollection() error = %v", err)
	}

	wantTexts := []string{"Document A", "Document C"}
	if !reflect.DeepEqual(texts, wantTexts) {
		t.Errorf("texts = %v, want %v", texts, wantTexts)
	}

	wantScores := []float32{0.95, 0.85}
	if !reflect.DeepEqual(scores, wantScores) {
		t.Errorf("scores = %v, want %v", scores, wantScores)
	}
}
