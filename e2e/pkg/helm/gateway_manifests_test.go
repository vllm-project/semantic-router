package helm

import (
	"bytes"
	"errors"
	"io"
	"io/fs"
	"os"
	"slices"
	"strings"
	"testing"

	"gopkg.in/yaml.v3"
)

// gatewayEnvoyImage is the Envoy of the gateway manifests. Envoy Gateway v1.8.6
// installs v1.38.8 by default, whose image still trusts the compromised eMudhra CAs.
const gatewayEnvoyImage = "docker.io/envoyproxy/envoy:distroless-v1.38.9"

type gatewayResource struct {
	Kind string `yaml:"kind"`
	Spec struct {
		Provider struct {
			Kubernetes struct {
				EnvoyDeployment struct {
					Container struct {
						Image string `yaml:"image"`
					} `yaml:"container"`
				} `yaml:"envoyDeployment"`
			} `yaml:"kubernetes"`
		} `yaml:"provider"`
		JSONPatches []struct {
			Operation struct {
				Value any `yaml:"value"`
			} `yaml:"operation"`
		} `yaml:"jsonPatches"`
	} `yaml:"spec"`
}

func TestGatewayManifestsFitTheGatewayReleases(t *testing.T) {
	proxies := 0
	for path, resources := range gatewayResources(t) {
		// Agent Router adds its processor only where an AIGatewayRoute is attached.
		agentRouter := slices.ContainsFunc(resources, func(resource gatewayResource) bool {
			return resource.Kind == "AIGatewayRoute"
		})
		for _, resource := range resources {
			if resource.Kind == "EnvoyProxy" {
				proxies++
				// An EnvoyProxy without a mergeType replaces the chart's default image.
				if image := resource.Spec.Provider.Kubernetes.EnvoyDeployment.Container.Image; image != gatewayEnvoyImage {
					t.Errorf("%s: the EnvoyProxy image is %q, want %q", path, image, gatewayEnvoyImage)
				}
			}
			for _, patch := range resource.Spec.JSONPatches {
				value, _ := patch.Operation.Value.(map[string]any)
				name, _ := value["name"].(string)
				// Agent Router puts its processor ahead of the first filter with this
				// prefix, and there it reads the model before the Router has chosen one.
				if agentRouter && strings.HasPrefix(name, "envoy.filters.http.lua") {
					t.Errorf("%s: the filter %q would move Agent Router ahead of the Router", path, name)
				}
			}
		}
	}
	if proxies == 0 {
		t.Fatal("found no EnvoyProxy")
	}
}

// gatewayResources reads the manifests that go with the releases of this package.
// The AIBrix and Dynamo guides install other Envoy Gateway releases.
func gatewayResources(t *testing.T) map[string][]gatewayResource {
	t.Helper()
	repository := os.DirFS("../../..")
	found := make(map[string][]gatewayResource)
	for _, root := range []string{"deploy/kubernetes", "e2e/profiles"} {
		err := fs.WalkDir(repository, root, func(path string, entry fs.DirEntry, err error) error {
			if err != nil {
				return err
			}
			if entry.IsDir() && (entry.Name() == "aibrix" || entry.Name() == "dynamo") {
				return fs.SkipDir
			}
			if !strings.HasSuffix(path, ".yaml") {
				return nil
			}
			data, err := fs.ReadFile(repository, path)
			if err != nil || !bytes.Contains(data, []byte("apiVersion: gateway.envoyproxy.io/")) {
				return err
			}
			for decoder := yaml.NewDecoder(bytes.NewReader(data)); ; {
				var resource gatewayResource
				if err := decoder.Decode(&resource); errors.Is(err, io.EOF) {
					return nil
				} else if err != nil {
					return err
				}
				found[path] = append(found[path], resource)
			}
		})
		if err != nil {
			t.Fatal(err)
		}
	}
	return found
}
