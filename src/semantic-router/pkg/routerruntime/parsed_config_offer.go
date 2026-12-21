package routerruntime

import (
	"sync"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
)

// parsedConfigSlot holds the one configuration offered to the next reload of
// the watched config file.
type parsedConfigSlot struct {
	mu    sync.Mutex
	offer *parsedConfigOffer
	last  uint64
}

type parsedConfigOffer struct {
	path, digest string
	cfg          *config.RouterConfig
	id           uint64
}

// OfferParsedConfig hands the reload of the config file at path the
// configuration already parsed from the document with digest, the hex SHA-256
// of the file's bytes, so the reload does not parse that document again. cfg
// must be what config.ParseFileBytes returns for the document at path, and
// nothing may change it once offered. A newer offer replaces an older one.
// withdraw drops the offer if no reload took it, for a write that failed.
func (r *Registry) OfferParsedConfig(path, digest string, cfg *config.RouterConfig) (withdraw func()) {
	if r == nil || path == "" || digest == "" || cfg == nil {
		return func() {}
	}
	slot := &r.parsedConfig
	slot.mu.Lock()
	defer slot.mu.Unlock()
	slot.last++
	id := slot.last
	slot.offer = &parsedConfigOffer{path: path, digest: digest, cfg: cfg, id: id}
	return func() {
		slot.mu.Lock()
		defer slot.mu.Unlock()
		if slot.offer != nil && slot.offer.id == id {
			slot.offer = nil
		}
	}
}

// TakeParsedConfig returns the configuration offered for the document with
// digest at path, or nil. A reload of the file empties the slot whatever it
// loads: an offer for another document belongs to a write that reload
// superseded, and that write's own reload parses it.
func (r *Registry) TakeParsedConfig(path, digest string) *config.RouterConfig {
	if r == nil {
		return nil
	}
	slot := &r.parsedConfig
	slot.mu.Lock()
	defer slot.mu.Unlock()
	offer := slot.offer
	if offer == nil || offer.path != path {
		return nil
	}
	slot.offer = nil
	if offer.digest != digest {
		return nil
	}
	return offer.cfg
}
