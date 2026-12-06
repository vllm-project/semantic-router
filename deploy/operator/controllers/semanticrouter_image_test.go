/*
Copyright 2026 vLLM Semantic Router Contributors.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
*/

package controllers

import (
	"path/filepath"
	"strings"
	"testing"
)

func TestRouterImageReferences(t *testing.T) {
	const repository = "registry.example.invalid:5000/router"
	digest := "@sha256:" + strings.Repeat("a", 64)
	cases := []struct {
		name  string
		image map[string]interface{}
		want  string
	}{
		{"digest default tag", map[string]interface{}{"repository": repository + digest}, repository + digest},
		{"tag and digest", map[string]interface{}{"repository": repository + ":v1" + digest}, repository + ":v1" + digest},
		{"digest explicit tag", map[string]interface{}{"repository": repository + digest, "tag": "v2"}, repository + digest},
		{"digest empty tag", map[string]interface{}{"repository": repository + digest, "tag": ""}, repository + digest},
		{"ordinary explicit tag", map[string]interface{}{"repository": repository, "tag": "v1"}, repository + ":v1"},
		{"ordinary default tag", map[string]interface{}{"repository": repository}, repository + ":latest"},
		{"ordinary empty tag", map[string]interface{}{"repository": repository, "tag": ""}, repository},
		{"registry prefix", map[string]interface{}{"repository": "router" + digest, "imageRegistry": "registry.example.invalid:5000"}, repository + digest},
	}
	for _, crd := range []string{
		filepath.Join("..", "config", "crd", "bases", "vllm.ai_semanticrouters.yaml"),
		filepath.Join("..", "bundle", "manifests", "vllm.ai_semanticrouters.yaml"),
	} {
		structural := loadSemanticRouterStructural(t, crd)
		for _, tc := range cases {
			t.Run(filepath.Base(filepath.Dir(crd))+"/"+tc.name, func(t *testing.T) {
				admitted := admitSemanticRouter(t, structural, map[string]interface{}{"image": tc.image})
				if _, explicit := tc.image["tag"]; !explicit && admitted.Spec.Image.Tag != "latest" {
					t.Fatalf("CRD tag default = %q, want latest", admitted.Spec.Image.Tag)
				}
				for _, mode := range []string{GatewayModeStandalone, GatewayModeIntegration} {
					r, sr := deploymentConfigTestRouter(t)
					sr.Spec.Image = admitted.Spec.Image
					deployment := reconcileDeploymentConfigTest(t, r, sr, mode)
					if got := deployment.Spec.Template.Spec.Containers[0].Image; got != tc.want {
						t.Errorf("%s: reconciled image = %q, want %q", mode, got, tc.want)
					}
				}
			})
		}
	}
}
