package k8s

import (
	"fmt"
	"net"
	"os"
	"strconv"
	"strings"

	"k8s.io/apimachinery/pkg/util/validation"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/apis/vllm.ai/v1alpha1"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
)

// Use the Kubernetes DNS search suffix so custom cluster domains work too.
func serviceDNSSuffix() string {
	data, _ := os.ReadFile("/etc/resolv.conf")
	for _, line := range strings.Split(string(data), "\n") {
		fields := strings.Fields(line)
		if len(fields) < 2 || fields[0] != "search" {
			continue
		}
		for _, suffix := range fields[1:] {
			suffix = strings.TrimSuffix(suffix, ".")
			if strings.HasPrefix(suffix, "svc.") && len(suffix) > len("svc.") {
				return suffix
			}
			if _, domain, ok := strings.Cut(suffix, ".svc."); ok && domain != "" {
				return "svc." + domain
			}
		}
	}
	return "svc.cluster.local"
}

func (c *CRDConverter) applyPoolBackends(pool *v1alpha1.IntelligentPool, cfg *config.CanonicalConfig) error {
	models := make(map[string]*config.CanonicalProviderModel, len(cfg.Providers.Models))
	for i := range cfg.Providers.Models {
		model := &cfg.Providers.Models[i]
		models[model.Name] = model
	}
	seen := make(map[string]bool, len(pool.Spec.Models))
	for _, entry := range pool.Spec.Models {
		if seen[entry.Name] {
			return fmt.Errorf("duplicate IntelligentPool model %q", entry.Name)
		}
		seen[entry.Name] = true
		if entry.Backend == nil {
			if entry.ProviderModelID != "" {
				return fmt.Errorf("IntelligentPool model %q: providerModelId requires a backend", entry.Name)
			}
			continue
		}
		if strings.Contains(entry.Name, "$") {
			return fmt.Errorf("invalid IntelligentPool model name: dollar signs are not allowed in Service-backed aliases")
		}
		for i, lora := range entry.LoRAs {
			if strings.Contains(lora.Name, "$") {
				return fmt.Errorf("IntelligentPool model %q: loras[%d].name: dollar signs are not allowed in Service-backed LoRA names", entry.Name, i)
			}
		}
		if err := c.applyPoolBackend(pool.Namespace, entry, models[entry.Name]); err != nil {
			return fmt.Errorf("IntelligentPool model %q: %w", entry.Name, err)
		}
	}
	return nil
}

func (c *CRDConverter) applyPoolBackend(namespace string, entry v1alpha1.ModelConfig, model *config.CanonicalProviderModel) error {
	if c.gatewayMode != config.GatewayStandalone {
		return fmt.Errorf("backend references require standalone mode")
	}
	if len(model.BackendRefs) > 0 || model.Deployment != "" {
		return fmt.Errorf("backend is already declared in static configuration")
	}
	if entry.Backend.Type != "service" {
		return fmt.Errorf("unsupported backend type %q", entry.Backend.Type)
	}
	service := entry.Backend.Service
	if len(validation.IsDNS1123Label(service.Name)) != 0 {
		return fmt.Errorf("invalid Service name %q", service.Name)
	}
	if len(validation.IsDNS1123Label(namespace)) != 0 {
		return fmt.Errorf("invalid Pool namespace %q", namespace)
	}
	if service.Port < 1 || service.Port > 65535 {
		return fmt.Errorf("invalid Service port %d", service.Port)
	}
	modelID := entry.ProviderModelID
	if modelID == "" {
		modelID = entry.Name
	}
	// These CR fields are literal identifiers. The canonical parser expands
	// environment variables, so reject substitution syntax before parsing.
	if strings.TrimSpace(modelID) != modelID || len(modelID) > 256 || strings.Contains(modelID, "$") {
		return fmt.Errorf("invalid providerModelId")
	}
	model.ProviderModelID = modelID
	// Per-provider static IDs take precedence in the catalog. The Pool owns
	// the model ID for the Service backend it supplies.
	model.ExternalModelIDs = nil
	host := service.Name + "." + namespace + "." + c.serviceDNSSuffix
	model.BackendRefs = []config.CanonicalBackendRef{{
		Name: service.Name, Provider: "vllm", Protocol: "http", Weight: 1,
		Endpoint: net.JoinHostPort(host, strconv.Itoa(int(service.Port))),
	}}
	return nil
}

// Existing pools can describe models without transport. Only enforce removal
// of previously active Pool backends so those deployments stay compatible.
func validateRemovedPoolBackends(previous *v1alpha1.IntelligentPool, cfg *config.CanonicalConfig) error {
	if previous == nil {
		return nil
	}
	references := map[string]string{cfg.Providers.Defaults.DefaultModel: "defaultModel"}
	for _, recipe := range cfg.Recipes {
		for _, decision := range recipe.Decisions {
			for _, ref := range decision.ModelRefs {
				references[ref.Model] = "decision " + decision.Name
			}
		}
	}
	backends := make(map[string]bool, len(cfg.Providers.Models))
	for _, model := range cfg.Providers.Models {
		backends[model.Name] = len(model.BackendRefs) != 0 || model.Deployment != ""
		for _, lora := range model.LoRAs {
			backends[lora.Name] = backends[model.Name]
		}
	}
	for _, model := range previous.Spec.Models {
		if model.Backend == nil {
			continue
		}
		if ref, ok := references[model.Name]; ok && !backends[model.Name] {
			return fmt.Errorf("cannot remove backend for model %q referenced by %s", model.Name, ref)
		}
		for _, lora := range model.LoRAs {
			if ref, ok := references[lora.Name]; ok && !backends[lora.Name] {
				return fmt.Errorf("cannot remove backend for LoRA %q referenced by %s", lora.Name, ref)
			}
		}
	}
	return nil
}
