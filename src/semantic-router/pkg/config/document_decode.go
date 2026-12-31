package config

import "gopkg.in/yaml.v3"

// DecodeDocument reads a configuration document for code that changes it and
// writes it again. It decodes the values as the loader does, so the written
// document means the same to the Router: to yaml.v3 an unquoted 2026-09-09 is
// a timestamp and an unquoted on is a string.
func DecodeDocument(data []byte) (map[string]interface{}, error) {
	// The loader's yaml.v2 decode lets duplicate keys pass; yaml.v3 refuses them.
	var checked map[string]interface{}
	if err := yaml.Unmarshal(data, &checked); err != nil {
		return nil, err
	}
	raw, err := parseRawConfigMap(data)
	if err != nil {
		return nil, err
	}
	document, _ := normalizeStructuredPayloadValue(raw).(map[string]interface{})
	return document, nil
}
