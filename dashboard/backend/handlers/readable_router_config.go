package handlers

import (
	routerconfig "github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
)

// readableRouterConfig is a Router config document as this Dashboard can read
// it: as written, or, for a document a newer Router wrote, without the fields
// this build does not know, which it names. Views read it; a writer never
// saves it, which would drop those fields.
func readableRouterConfig(data []byte) ([]byte, []string) {
	readable, unknown, err := routerconfig.WithoutUnknownFields(data)
	if err != nil {
		return data, nil
	}
	return readable, unknown
}
