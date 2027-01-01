package config

import (
	"fmt"
	"reflect"
	"sort"

	"gopkg.in/yaml.v2"
)

// WithoutUnknownFields returns a canonical config document without the fields
// this build does not know, such as those a newer Router added, and the
// loader's diagnostic for each field it removed. A document with no unknown
// field comes back as it was, with no diagnostic. It is for a reader that
// shows what it can of such a document; a writer must not save the result,
// which has lost those fields.
func WithoutUnknownFields(data []byte) ([]byte, []string, error) {
	canonical, err := CanonicalConfigBytes(data)
	if err != nil {
		return nil, nil, err
	}
	raw, err := parseRawConfigMap(canonical)
	if err != nil {
		return nil, nil, err
	}
	if err = validateAndNormalizeRawConfig(raw); err != nil {
		return nil, nil, err
	}
	var removed []string
	stripUnknownFields(raw, reflect.TypeOf(CanonicalConfig{}), "", &removed)
	if len(removed) == 0 {
		return data, nil, nil
	}
	sort.Strings(removed)
	stripped, err := yaml.Marshal(raw)
	if err != nil {
		return nil, nil, fmt.Errorf("failed to marshal config without unknown fields: %w", err)
	}
	return stripped, removed, nil
}

// stripUnknownFields deletes from raw, in place, the keys collectUnknownFields
// reports for t, and walks the known ones as it does.
func stripUnknownFields(raw interface{}, t reflect.Type, path string, removed *[]string) {
	t = derefType(t)
	if t.Kind() != reflect.Struct {
		return
	}
	known := collectKnownFields(t)
	if len(known) == 0 {
		return
	}
	if extensible, ok := reflect.New(t).Interface().(interface{ extensionFields() []string }); ok {
		for _, name := range extensible.extensionFields() {
			known[name] = fieldEntry{}
		}
	}
	for key, value := range stringKeyedEntries(raw) {
		entry, ok := known[key]
		if !ok {
			*removed = append(*removed, formatUnknownField(key, path, known))
			deleteStringKey(raw, key)
			continue
		}
		stripUnknownFieldsInValue(value, entry.fieldType, joinPath(path, key), removed)
	}
}

func stripUnknownFieldsInValue(value interface{}, fieldType reflect.Type, path string, removed *[]string) {
	if fieldType == nil {
		return
	}
	ft := derefType(fieldType)
	switch ft.Kind() {
	case reflect.Struct:
		stripUnknownFields(value, ft, path, removed)
	case reflect.Slice:
		elem := derefType(ft.Elem())
		items, ok := value.([]interface{})
		if !ok || elem.Kind() != reflect.Struct {
			return
		}
		for index, item := range items {
			stripUnknownFields(item, elem, fmt.Sprintf("%s[%d]", path, index), removed)
		}
	case reflect.Map:
		elem := derefType(ft.Elem())
		if elem.Kind() != reflect.Struct {
			return
		}
		for key, item := range stringKeyedEntries(value) {
			stripUnknownFields(item, elem, joinPath(path, key), removed)
		}
	}
}

// stringKeyedEntries is a mapping's entries by string key, from either map
// shape the YAML decoder produces; nil for anything else.
func stringKeyedEntries(value interface{}) map[string]interface{} {
	switch typed := value.(type) {
	case map[string]interface{}:
		entries := make(map[string]interface{}, len(typed))
		for key, item := range typed {
			entries[key] = item
		}
		return entries
	case map[interface{}]interface{}:
		entries := make(map[string]interface{}, len(typed))
		for key, item := range typed {
			if name, ok := key.(string); ok {
				entries[name] = item
			}
		}
		return entries
	}
	return nil
}

func deleteStringKey(value interface{}, key string) {
	switch typed := value.(type) {
	case map[string]interface{}:
		delete(typed, key)
	case map[interface{}]interface{}:
		delete(typed, key)
	}
}
