package store

import (
	"database/sql"
	"encoding/json"
	"fmt"
	"reflect"
)

func nullableIntArg(value *int) interface{} {
	if value == nil {
		return nil
	}
	return *value
}

func nullableFloat64Arg(value *float64) interface{} {
	if value == nil {
		return nil
	}
	return *value
}

func nullableStringArg(value *string) interface{} {
	if value == nil {
		return nil
	}
	return *value
}

// emptyStringSQL maps "" to SQL NULL for optional VARCHAR columns.
func emptyStringSQL(s string) interface{} {
	if s == "" {
		return nil
	}
	return s
}

// nullableJSONArg maps empty or nil encoded JSON bytes to untyped nil so
// lib/pq binds SQL NULL rather than a typed-nil []byte.
func nullableJSONArg(b []byte) interface{} {
	if len(b) == 0 {
		return nil
	}
	return b
}

func assignUsageCostFields(
	record *Record,
	promptTokens sql.NullInt64,
	cachedPromptTokens sql.NullInt64,
	cacheWriteTokens sql.NullInt64,
	completionTokens sql.NullInt64,
	totalTokens sql.NullInt64,
	actualCost sql.NullFloat64,
	baselineCost sql.NullFloat64,
	costSavings sql.NullFloat64,
	currency sql.NullString,
	baselineModel sql.NullString,
) {
	if promptTokens.Valid {
		value := int(promptTokens.Int64)
		record.PromptTokens = &value
	}
	if cachedPromptTokens.Valid {
		value := int(cachedPromptTokens.Int64)
		record.CachedPromptTokens = &value
	}
	if cacheWriteTokens.Valid {
		value := int(cacheWriteTokens.Int64)
		record.CacheWriteTokens = &value
	}
	if completionTokens.Valid {
		value := int(completionTokens.Int64)
		record.CompletionTokens = &value
	}
	if totalTokens.Valid {
		value := int(totalTokens.Int64)
		record.TotalTokens = &value
	}
	if actualCost.Valid {
		value := actualCost.Float64
		record.ActualCost = &value
	}
	if baselineCost.Valid {
		value := baselineCost.Float64
		record.BaselineCost = &value
	}
	if costSavings.Valid {
		value := costSavings.Float64
		record.CostSavings = &value
	}
	if currency.Valid {
		value := currency.String
		record.Currency = &value
	}
	if baselineModel.Valid {
		value := baselineModel.String
		record.BaselineModel = &value
	}
}

func unmarshalReplayOptionalJSON(data []byte, target interface{}) error {
	if len(data) == 0 || string(data) == "null" {
		return nil
	}
	return json.Unmarshal(data, target)
}

func marshalReplayOptionalJSON(value interface{}) ([]byte, error) {
	if value == nil {
		return nil, nil
	}
	v := reflect.ValueOf(value)
	switch v.Kind() {
	case reflect.Pointer, reflect.Slice, reflect.Map, reflect.Interface, reflect.Func, reflect.Chan:
		if v.IsNil() {
			return nil, nil
		}
	}
	return json.Marshal(value)
}

// marshalPostgresUsageCostJSON encodes the JSONB columns a usage update
// writes: the provider prompt-cache accounting and the cost accounting.
func marshalPostgresUsageCostJSON(usage UsageCost) ([]byte, []byte, error) {
	providerCache, err := marshalReplayOptionalJSON(usage.ProviderCache)
	if err != nil {
		return nil, nil, fmt.Errorf("marshal provider cache accounting: %w", err)
	}
	costAccounting, err := marshalReplayOptionalJSON(usage.CostAccounting)
	if err != nil {
		return nil, nil, fmt.Errorf("marshal cost accounting: %w", err)
	}
	return sanitizePostgresJSON(providerCache), sanitizePostgresJSON(costAccounting), nil
}
