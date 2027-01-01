//go:build !windows

package apiserver

import (
	"net/http"
	"time"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/clientauth"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/publicmodels"
)

// handleOpenAIModels uses the published config and policy from the same
// snapshot. The serving owner's active policy covers the reload handoff.
func (s *ClassificationAPIServer) handleOpenAIModels(w http.ResponseWriter, r *http.Request) {
	snapshot := s.activeConfigSnapshot()
	var cfg *config.RouterConfig
	var served *clientauth.Policy
	if snapshot != nil {
		cfg, served = snapshot.Config(), snapshot.ClientAuth()
	} else {
		cfg = s.currentConfig()
	}
	var active *clientauth.Policy
	if s.runtimeRegistry != nil {
		active = s.runtimeRegistry.ActiveClientAuth()
	}
	resp := publicmodels.NewClientOpenAIModelList(cfg, time.Now().Unix(), served, active, r.Header.Get("Authorization"))
	w.Header().Set("Cache-Control", "no-store")
	s.writeJSONResponse(w, http.StatusOK, resp)
}
