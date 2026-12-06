// Runtime metrics collector: observes a fleet without issuing inference.
package main

import (
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"net/http"
	"os"
	"os/signal"
	"strings"
	"time"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/runtimemetrics/vllmrouter"
)

type owners map[string]string

func (o owners) String() string { return "model-scoped scheduler owners" }
func (o owners) Set(value string) error {
	model, endpoint, ok := strings.Cut(value, "=")
	if !ok || model == "" || endpoint == "" || len(o) >= 16 {
		return fmt.Errorf("owner must be MODEL=BASE_URL (maximum 16)")
	}
	if _, exists := o[model]; exists {
		return fmt.Errorf("duplicate owner model")
	}
	o[model] = endpoint
	return nil
}

func main() {
	os.Exit(run())
}

func run() int {
	endpoint := flag.String("endpoint", "http://127.0.0.1:8000", "vllm-router base URL")
	token := flag.String("token-env", "", "environment variable holding the API bearer token")
	interval := flag.Duration("interval", time.Second, "observation interval")
	timeout := flag.Duration("timeout", 250*time.Millisecond, "HTTP request deadline")
	samples := flag.Int("samples", 1, "number of observations")
	configured := owners{}
	flag.Var(configured, "owner", "repeatable MODEL=BASE_URL for model-scoped scheduling diagnostics")
	flag.Parse()
	if *samples < 1 || *interval <= 0 || *timeout <= 0 {
		fmt.Fprintln(os.Stderr, "invalid observation bounds")
		return 2
	}
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt)
	defer stop()
	source := &vllmrouter.VLLMRouter{URL: *endpoint, TokenEnv: *token, SchedulingEndpoints: configured, Client: &http.Client{Timeout: *timeout, CheckRedirect: func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse }}}
	encoder := json.NewEncoder(os.Stdout)
	for i := 0; i < *samples; i++ {
		snapshot, err := source.Snapshot(ctx)
		if err != nil {
			fmt.Fprintln(os.Stderr, err)
			return 1
		}
		if err := encoder.Encode(snapshot); err != nil {
			fmt.Fprintln(os.Stderr, err)
			return 1
		}
		if i+1 < *samples {
			select {
			case <-ctx.Done():
				return 0
			case <-time.After(*interval):
			}
		}
	}
	return 0
}
