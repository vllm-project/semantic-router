package config

import (
	"fmt"
	"math"
	"strings"
)

func ValidateRequestParamsPluginConfig(cfg *RequestParamsPluginConfig) error {
	if cfg == nil {
		return nil
	}
	// The Router streams the answer exactly when the client asks for a stream,
	// so stripping stream would answer a stream reader with one JSON body.
	for _, field := range cfg.BlockedParams {
		if strings.TrimSpace(field) == "stream" {
			return fmt.Errorf("blocked_params cannot include stream: the Router streams the answer when the client asks for a stream")
		}
	}
	if cfg.DefaultMaxTokens != nil {
		if err := cfg.DefaultMaxTokens.Validate(); err != nil {
			return err
		}
		if cfg.DefaultMaxTokens.IsAuto() && cfg.MaxTokensLimit != nil && *cfg.MaxTokensLimit <= 0 {
			return fmt.Errorf("automatic default_max_tokens requires a positive max_tokens_limit when configured")
		}
	}
	// A limit caps the client's value, so a non-positive one would rewrite every
	// request to an invalid max_tokens or n.
	if cfg.MaxTokensLimit != nil && *cfg.MaxTokensLimit <= 0 {
		return fmt.Errorf("max_tokens_limit must be positive, got %d", *cfg.MaxTokensLimit)
	}
	if cfg.MaxN != nil && *cfg.MaxN <= 0 {
		return fmt.Errorf("max_n must be positive, got %d", *cfg.MaxN)
	}
	return validateRequestParamsSamplingDefaults(cfg)
}

func validateRequestParamsSamplingDefaults(cfg *RequestParamsPluginConfig) error {
	if cfg.Temperature != nil && (!finiteSamplingFloat(*cfg.Temperature) || *cfg.Temperature < 0 || *cfg.Temperature > 2) {
		return fmt.Errorf("temperature must be between 0 and 2, got %v", *cfg.Temperature)
	}
	if cfg.TopP != nil && (!finiteSamplingFloat(*cfg.TopP) || *cfg.TopP < 0 || *cfg.TopP > 1) {
		return fmt.Errorf("top_p must be between 0 and 1, got %v", *cfg.TopP)
	}
	if cfg.TopK != nil && *cfg.TopK < -1 {
		return fmt.Errorf("top_k must be -1, zero, or positive, got %d", *cfg.TopK)
	}
	if cfg.MinP != nil && (!finiteSamplingFloat(*cfg.MinP) || *cfg.MinP < 0 || *cfg.MinP > 1) {
		return fmt.Errorf("min_p must be between 0 and 1, got %v", *cfg.MinP)
	}
	if cfg.RepetitionPenalty != nil && (!finiteSamplingFloat(*cfg.RepetitionPenalty) || *cfg.RepetitionPenalty <= 0) {
		return fmt.Errorf("repetition_penalty must be finite and positive, got %v", *cfg.RepetitionPenalty)
	}
	if cfg.FrequencyPenalty != nil && (!finiteSamplingFloat(*cfg.FrequencyPenalty) || *cfg.FrequencyPenalty < -2 || *cfg.FrequencyPenalty > 2) {
		return fmt.Errorf("frequency_penalty must be between -2 and 2, got %v", *cfg.FrequencyPenalty)
	}
	if cfg.PresencePenalty != nil && (!finiteSamplingFloat(*cfg.PresencePenalty) || *cfg.PresencePenalty < -2 || *cfg.PresencePenalty > 2) {
		return fmt.Errorf("presence_penalty must be between -2 and 2, got %v", *cfg.PresencePenalty)
	}
	return nil
}

func finiteSamplingFloat(value float64) bool {
	return !math.IsNaN(value) && !math.IsInf(value, 0)
}
