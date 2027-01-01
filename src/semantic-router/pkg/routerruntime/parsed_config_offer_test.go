package routerruntime

import (
	"testing"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
)

func TestAParsedConfigIsTakenOnceByTheReloadOfItsDocument(t *testing.T) {
	registry := NewRegistry(nil)
	cfg := &config.RouterConfig{}
	registry.OfferParsedConfig("/cfg/config.yaml", "pushed", cfg)
	if registry.TakeParsedConfig("/other/config.yaml", "pushed") != nil {
		t.Fatal("the reload of another file took the parse")
	}
	if registry.TakeParsedConfig("/cfg/config.yaml", "pushed") != cfg {
		t.Fatal("the reload of the document did not take its parse")
	}
	if registry.TakeParsedConfig("/cfg/config.yaml", "pushed") != nil {
		t.Fatal("the parse was taken twice")
	}
}

func TestAReloadOfAnotherDocumentDropsTheParse(t *testing.T) {
	registry := NewRegistry(nil)
	registry.OfferParsedConfig("/cfg/config.yaml", "pushed", &config.RouterConfig{})
	if registry.TakeParsedConfig("/cfg/config.yaml", "edited") != nil {
		t.Fatal("the reload of another document took the parse")
	}
	if registry.TakeParsedConfig("/cfg/config.yaml", "pushed") != nil {
		t.Fatal("the parse outlived the reload of another document")
	}
}

func TestAWithdrawnParseIsNotTakenAndANewerOneStays(t *testing.T) {
	registry := NewRegistry(nil)
	withdraw := registry.OfferParsedConfig("/cfg/config.yaml", "first", &config.RouterConfig{})
	withdraw()
	if registry.TakeParsedConfig("/cfg/config.yaml", "first") != nil {
		t.Fatal("a withdrawn parse was taken")
	}

	withdrawOlder := registry.OfferParsedConfig("/cfg/config.yaml", "older", &config.RouterConfig{})
	newer := &config.RouterConfig{}
	registry.OfferParsedConfig("/cfg/config.yaml", "newer", newer)
	withdrawOlder()
	if registry.TakeParsedConfig("/cfg/config.yaml", "newer") != newer {
		t.Fatal("withdrawing a replaced parse dropped the newer one")
	}

	var none *Registry
	none.OfferParsedConfig("/cfg/config.yaml", "pushed", &config.RouterConfig{})()
	if none.TakeParsedConfig("/cfg/config.yaml", "pushed") != nil {
		t.Fatal("a nil registry handed over a parse")
	}
}
