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
// active to candidate. Both inputs are redacted before any comparison occurs so
// plaintext credentials never appear in diff output.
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
	differ.diffValues("", redactedActive, redactedCandidate)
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

func (d *configDiffer) diffValues(path string, oldVal, newVal interface{}) {
	if d.truncated || reflect.DeepEqual(oldVal, newVal) {
		return
	}

	oldMap, oldIsMap := oldVal.(map[string]interface{})
	newMap, newIsMap := newVal.(map[string]interface{})
	if oldIsMap && newIsMap {
		d.diffMaps(path, oldMap, newMap)
		return
	}

	oldSlice, oldIsSlice := oldVal.([]interface{})
	newSlice, newIsSlice := newVal.([]interface{})
	if oldIsSlice && newIsSlice {
		d.diffSlices(path, oldSlice, newSlice)
		return
	}

	d.appendChanged(path, oldVal, newVal)
}

func (d *configDiffer) diffMaps(path string, oldMap, newMap map[string]interface{}) {
	keys := make([]string, 0, len(oldMap)+len(newMap))
	seen := make(map[string]struct{}, len(oldMap)+len(newMap))
	for k := range oldMap {
		seen[k] = struct{}{}
		keys = append(keys, k)
	}
	for k := range newMap {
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
		oldChild, inOld := oldMap[key]
		newChild, inNew := newMap[key]
		switch {
		case !inOld && inNew:
			d.appendAdded(childPath, newChild)
		case inOld && !inNew:
			d.appendRemoved(childPath, oldChild)
		default:
			d.diffValues(childPath, oldChild, newChild)
		}
	}
}

func (d *configDiffer) diffSlices(path string, oldSlice, newSlice []interface{}) {
	if keyField, oldByKey, newByKey, ok := matchNamedSlice(path, oldSlice, newSlice); ok {
		d.diffNamedSlice(path, keyField, oldByKey, newByKey)
		return
	}

	maxLen := len(oldSlice)
	if len(newSlice) > maxLen {
		maxLen = len(newSlice)
	}
	for i := 0; i < maxLen; i++ {
		if d.truncated {
			return
		}
		childPath := fmt.Sprintf("%s[%d]", path, i)
		switch {
		case i >= len(oldSlice):
			d.appendAdded(childPath, newSlice[i])
		case i >= len(newSlice):
			d.appendRemoved(childPath, oldSlice[i])
		default:
			d.diffValues(childPath, oldSlice[i], newSlice[i])
		}
	}
}

func (d *configDiffer) diffNamedSlice(
	path string,
	keyField string,
	oldByKey map[string]interface{},
	newByKey map[string]interface{},
) {
	keys := make([]string, 0, len(oldByKey)+len(newByKey))
	seen := make(map[string]struct{}, len(oldByKey)+len(newByKey))
	for k := range oldByKey {
		seen[k] = struct{}{}
		keys = append(keys, k)
	}
	for k := range newByKey {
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
		oldChild, inOld := oldByKey[key]
		newChild, inNew := newByKey[key]
		switch {
		case !inOld && inNew:
			d.appendAdded(childPath, newChild)
		case inOld && !inNew:
			d.appendRemoved(childPath, oldChild)
		default:
			d.diffValues(childPath, oldChild, newChild)
		}
	}
}

func matchNamedSlice(
	path string,
	oldSlice, newSlice []interface{},
) (string, map[string]interface{}, map[string]interface{}, bool) {
	var keyField string
	switch path {
	case "providers.models", "recipes", "entrypoints", "listeners":
		keyField = "name"
	default:
		return "", nil, nil, false
	}
	oldByKey, ok := indexSliceByStringField(oldSlice, keyField)
	if !ok {
		return "", nil, nil, false
	}
	newByKey, ok := indexSliceByStringField(newSlice, keyField)
	if !ok {
		return "", nil, nil, false
	}
	return keyField, oldByKey, newByKey, true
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
	s, ok := val.(string)
	if !ok || len(s) <= maxDiffStringBytes {
		return val
	}
	cut := maxDiffStringBytes
	for cut > 0 && !utf8.RuneStart(s[cut]) {
		cut--
	}
	return s[:cut] + "..."
}
