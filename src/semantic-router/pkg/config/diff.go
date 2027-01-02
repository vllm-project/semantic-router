package config

import (
	"fmt"
	"reflect"
	"sort"
	"strings"
	"unicode/utf8"
)

// MaxDiffEntries bounds the total number of added, removed, and changed items
// returned by a single active-versus-candidate config diff.
const MaxDiffEntries = 500

const maxDiffStringBytes = 512

// ConfigDiffEntry represents one redacted active-versus-candidate difference.
type ConfigDiffEntry struct {
	Path string      `json:"path"`
	Old  interface{} `json:"old"`
	New  interface{} `json:"new"`
}

// ConfigDiff is a bounded, schema-aware redacted diff between two router configs.
type ConfigDiff struct {
	Added     []ConfigDiffEntry `json:"added"`
	Removed   []ConfigDiffEntry `json:"removed"`
	Changed   []ConfigDiffEntry `json:"changed"`
	Truncated bool              `json:"truncated"`
}

// DiffDocuments computes a deterministic, bounded, secret-redacted diff from
// active to candidate. Secret values are always redacted before emitting entries,
// while raw values are compared so plaintext secret rotations remain visible as
// [REDACTED] -> [REDACTED] changes.
func DiffDocuments(active, candidate interface{}, maxEntries int) *ConfigDiff {
	if maxEntries <= 0 {
		maxEntries = MaxDiffEntries
	}
	redactedActive := RedactSensitiveValue(active)
	redactedCandidate := RedactSensitiveValue(candidate)

	differ := &configDiffer{
		maxEntries: maxEntries,
		added:      []ConfigDiffEntry{},
		removed:    []ConfigDiffEntry{},
		changed:    []ConfigDiffEntry{},
	}
	differ.diffValues("", active, candidate, redactedActive, redactedCandidate)
	return &ConfigDiff{
		Added:     differ.added,
		Removed:   differ.removed,
		Changed:   differ.changed,
		Truncated: differ.truncated,
	}
}

type configDiffer struct {
	maxEntries int
	added      []ConfigDiffEntry
	removed    []ConfigDiffEntry
	changed    []ConfigDiffEntry
	truncated  bool
}

func (d *configDiffer) count() int {
	return len(d.added) + len(d.removed) + len(d.changed)
}

func (d *configDiffer) appendAdded(path string, newVal interface{}) {
	if d.truncated {
		return
	}
	if d.count() >= d.maxEntries {
		d.truncated = true
		return
	}
	d.added = append(d.added, ConfigDiffEntry{
		Path: path,
		Old:  nil,
		New:  sanitizeDiffValue(newVal),
	})
}

func (d *configDiffer) appendRemoved(path string, oldVal interface{}) {
	if d.truncated {
		return
	}
	if d.count() >= d.maxEntries {
		d.truncated = true
		return
	}
	d.removed = append(d.removed, ConfigDiffEntry{
		Path: path,
		Old:  sanitizeDiffValue(oldVal),
		New:  nil,
	})
}

func (d *configDiffer) appendChanged(path string, oldVal, newVal interface{}) {
	if d.truncated {
		return
	}
	if d.count() >= d.maxEntries {
		d.truncated = true
		return
	}
	d.changed = append(d.changed, ConfigDiffEntry{
		Path: path,
		Old:  sanitizeDiffValue(oldVal),
		New:  sanitizeDiffValue(newVal),
	})
}

func (d *configDiffer) diffValues(
	path string,
	rawOld, rawNew interface{},
	redOld, redNew interface{},
) {
	if d.truncated {
		return
	}

	rawOldMap, rawOldIsMap := rawOld.(map[string]interface{})
	rawNewMap, rawNewIsMap := rawNew.(map[string]interface{})
	redOldMap, redOldIsMap := redOld.(map[string]interface{})
	redNewMap, redNewIsMap := redNew.(map[string]interface{})
	if rawOldIsMap && rawNewIsMap && redOldIsMap && redNewIsMap {
		d.diffMaps(path, rawOldMap, rawNewMap, redOldMap, redNewMap)
		return
	}

	rawOldSlice, rawOldIsSlice := rawOld.([]interface{})
	rawNewSlice, rawNewIsSlice := rawNew.([]interface{})
	redOldSlice, redOldIsSlice := redOld.([]interface{})
	redNewSlice, redNewIsSlice := redNew.([]interface{})
	if rawOldIsSlice && rawNewIsSlice && redOldIsSlice && redNewIsSlice {
		d.diffSlices(path, rawOldSlice, rawNewSlice, redOldSlice, redNewSlice)
		return
	}

	if reflect.DeepEqual(redOld, redNew) && reflect.DeepEqual(rawOld, rawNew) {
		return
	}

	d.appendChanged(path, redOld, redNew)
}

func (d *configDiffer) diffMaps(
	path string,
	rawOldMap, rawNewMap map[string]interface{},
	redOldMap, redNewMap map[string]interface{},
) {
	keys := make([]string, 0, len(redOldMap)+len(redNewMap))
	seen := make(map[string]struct{}, len(redOldMap)+len(redNewMap))
	for k := range redOldMap {
		seen[k] = struct{}{}
		keys = append(keys, k)
	}
	for k := range redNewMap {
		if _, ok := seen[k]; !ok {
			seen[k] = struct{}{}
			keys = append(keys, k)
		}
	}
	sort.Strings(keys)

	for _, key := range keys {
		if d.truncated {
			return
		}
		childPath := joinDiffPath(path, key)
		redOldChild, inOld := redOldMap[key]
		redNewChild, inNew := redNewMap[key]
		switch {
		case !inOld && inNew:
			d.appendAdded(childPath, redNewChild)
		case inOld && !inNew:
			d.appendRemoved(childPath, redOldChild)
		default:
			d.diffValues(childPath, rawOldMap[key], rawNewMap[key], redOldChild, redNewChild)
		}
	}
}

func (d *configDiffer) diffSlices(
	path string,
	rawOldSlice, rawNewSlice []interface{},
	redOldSlice, redNewSlice []interface{},
) {
	if keyField, rawOldByKey, rawNewByKey, redOldByKey, redNewByKey, ok := matchNamedSlice(
		path, rawOldSlice, rawNewSlice, redOldSlice, redNewSlice,
	); ok {
		d.diffNamedSlice(path, keyField, rawOldByKey, rawNewByKey, redOldByKey, redNewByKey)
		return
	}

	maxLen := len(redOldSlice)
	if len(redNewSlice) > maxLen {
		maxLen = len(redNewSlice)
	}
	for i := 0; i < maxLen; i++ {
		if d.truncated {
			return
		}
		childPath := fmt.Sprintf("%s[%d]", path, i)
		switch {
		case i >= len(redOldSlice):
			d.appendAdded(childPath, redNewSlice[i])
		case i >= len(redNewSlice):
			d.appendRemoved(childPath, redOldSlice[i])
		default:
			d.diffValues(childPath, rawOldSlice[i], rawNewSlice[i], redOldSlice[i], redNewSlice[i])
		}
	}
}

func (d *configDiffer) diffNamedSlice(
	path string,
	keyField string,
	rawOldByKey, rawNewByKey map[string]interface{},
	redOldByKey, redNewByKey map[string]interface{},
) {
	keys := make([]string, 0, len(redOldByKey)+len(redNewByKey))
	seen := make(map[string]struct{}, len(redOldByKey)+len(redNewByKey))
	for k := range redOldByKey {
		seen[k] = struct{}{}
		keys = append(keys, k)
	}
	for k := range redNewByKey {
		if _, ok := seen[k]; !ok {
			seen[k] = struct{}{}
			keys = append(keys, k)
		}
	}
	sort.Strings(keys)

	for _, key := range keys {
		if d.truncated {
			return
		}
		childPath := fmt.Sprintf("%s[%s=%q]", path, keyField, key)
		redOldChild, inOld := redOldByKey[key]
		redNewChild, inNew := redNewByKey[key]
		switch {
		case !inOld && inNew:
			d.appendAdded(childPath, redNewChild)
		case inOld && !inNew:
			d.appendRemoved(childPath, redOldChild)
		default:
			d.diffValues(childPath, rawOldByKey[key], rawNewByKey[key], redOldChild, redNewChild)
		}
	}
}

func matchNamedSlice(
	path string,
	rawOldSlice, rawNewSlice []interface{},
	redOldSlice, redNewSlice []interface{},
) (
	string,
	map[string]interface{},
	map[string]interface{},
	map[string]interface{},
	map[string]interface{},
	bool,
) {
	var keyField string
	switch path {
	case "providers.models", "recipes", "entrypoints", "listeners":
		keyField = "name"
	default:
		return "", nil, nil, nil, nil, false
	}
	rawOldByKey, ok := indexSliceByStringField(rawOldSlice, keyField)
	if !ok {
		return "", nil, nil, nil, nil, false
	}
	rawNewByKey, ok := indexSliceByStringField(rawNewSlice, keyField)
	if !ok {
		return "", nil, nil, nil, nil, false
	}
	redOldByKey, ok := indexSliceByStringField(redOldSlice, keyField)
	if !ok {
		return "", nil, nil, nil, nil, false
	}
	redNewByKey, ok := indexSliceByStringField(redNewSlice, keyField)
	if !ok {
		return "", nil, nil, nil, nil, false
	}
	return keyField, rawOldByKey, rawNewByKey, redOldByKey, redNewByKey, true
}

func indexSliceByStringField(items []interface{}, field string) (map[string]interface{}, bool) {
	if len(items) == 0 {
		return map[string]interface{}{}, true
	}
	indexed := make(map[string]interface{}, len(items))
	for _, item := range items {
		m, ok := item.(map[string]interface{})
		if !ok {
			return nil, false
		}
		rawName, exists := m[field]
		if !exists {
			return nil, false
		}
		name, ok := rawName.(string)
		if !ok || strings.TrimSpace(name) == "" {
			return nil, false
		}
		if _, dup := indexed[name]; dup {
			return nil, false
		}
		indexed[name] = m
	}
	return indexed, true
}

func joinDiffPath(base, segment string) string {
	if base == "" {
		return segment
	}
	return base + "." + segment
}

func sanitizeDiffValue(val interface{}) interface{} {
	switch typed := val.(type) {
	case string:
		if len(typed) <= maxDiffStringBytes {
			return typed
		}
		cut := maxDiffStringBytes
		for cut > 0 && !utf8.RuneStart(typed[cut]) {
			cut--
		}
		return typed[:cut] + "..."
	case map[string]interface{}:
		out := make(map[string]interface{}, len(typed))
		for k, nested := range typed {
			out[k] = sanitizeDiffValue(nested)
		}
		return out
	case []interface{}:
		out := make([]interface{}, len(typed))
		for i, nested := range typed {
			out[i] = sanitizeDiffValue(nested)
		}
		return out
	default:
		return val
	}
}
