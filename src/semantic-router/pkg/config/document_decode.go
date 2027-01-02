package config

import "gopkg.in/yaml.v3"

// DecodeDocument reads a configuration document for code that changes it and
// writes it again, with the scalar rules of the Router's loader: an unquoted date
// stays text, and a plain YAML 1.1 boolean word is the boolean the loader reads,
// so a recipe named on and a reference to true name the same recipe.
func DecodeDocument(data []byte) (map[string]interface{}, error) {
	var root yaml.Node
	if err := yaml.Unmarshal(data, &root); err != nil {
		return nil, err
	}
	readLoaderScalars(&root)
	var document map[string]interface{}
	if err := root.Decode(&document); err != nil {
		return nil, err
	}
	if document == nil {
		return map[string]interface{}{}, nil
	}
	return document, nil
}

func readLoaderScalars(node *yaml.Node) {
	if node.Kind == yaml.ScalarNode {
		switch node.ShortTag() {
		case "!!timestamp":
			node.Tag = "!!str"
		case "!!str":
			if node.Style == 0 {
				if boolean, ok := yaml11Boolean(node.Value); ok {
					node.Tag = "!!bool"
					node.Value = boolean
				}
			}
		}
	}
	for _, child := range node.Content {
		readLoaderScalars(child)
	}
}

// yaml11Boolean answers the boolean a plain YAML 1.1 word stands for; yaml.v3
// reads those words as text.
func yaml11Boolean(text string) (string, bool) {
	switch text {
	case "y", "Y", "yes", "Yes", "YES", "on", "On", "ON":
		return "true", true
	case "n", "N", "no", "No", "NO", "off", "Off", "OFF":
		return "false", true
	}
	return "", false
}
