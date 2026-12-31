package config

import "gopkg.in/yaml.v3"

// DecodeDocument reads a configuration document for code that changes it and
// writes it again. An unquoted date stays the text it is in the document, as the
// Router's loader reads it. On its own, yaml.v3 makes such a date a timestamp and
// writes it with a time of day.
func DecodeDocument(data []byte) (map[string]interface{}, error) {
	var root yaml.Node
	if err := yaml.Unmarshal(data, &root); err != nil {
		return nil, err
	}
	readTimestampsAsText(&root)
	var document map[string]interface{}
	if err := root.Decode(&document); err != nil {
		return nil, err
	}
	if document == nil {
		return map[string]interface{}{}, nil
	}
	return document, nil
}

func readTimestampsAsText(node *yaml.Node) {
	if node.Kind == yaml.ScalarNode && node.ShortTag() == "!!timestamp" {
		node.Tag = "!!str"
	}
	for _, child := range node.Content {
		readTimestampsAsText(child)
	}
}
