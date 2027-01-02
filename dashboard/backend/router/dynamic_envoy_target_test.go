package router

import (
	"errors"
	"os"
	"path/filepath"
	"testing"
)

func TestResolveDynamicEnvoyTargetSelectsStandalonePrimaryListener(t *testing.T) {
	t.Setenv("VLLM_SR_GATEWAY", "standalone")
	t.Setenv("VLLM_SR_PORT_OFFSET", "100")
	const firstTLS = "  - address: 0.0.0.0\n    port: 18443\n    tls: {cert_file: certs/tls.crt, key_file: certs/tls.key}\n"
	const secondTLS = "  - port: 18444\n    tls: {cert_file: certs/other.crt, key_file: certs/other.key}\n"
	const firstHTTP = "  - address: 0.0.0.0\n    port: 18899\n"
	const secondHTTP = "  - port: 18900\n"
	cases := []struct {
		name, listeners, configured, want string
	}{
		{"TLS first", firstTLS + firstHTTP + secondHTTP, "http://router-service:18899", "http://router-service:18999"},
		{"plaintext first", firstHTTP + firstTLS + secondHTTP, "https://router-service:18443", "http://router-service:18999"},
		{"TLS only", firstTLS + secondTLS, "http://router-service:18899", "https://router-service:18543"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			data := []byte("version: v0.5\nlisteners:\n" + tc.listeners)
			target, err := resolveDynamicEnvoyTarget(tc.configured, data)
			if err != nil || target.String() != tc.want {
				t.Fatalf("target = %v, err = %v, want %s", target, err, tc.want)
			}
		})
	}
}

func TestResolveDynamicEnvoyTargetPreservesExtprocScheme(t *testing.T) {
	t.Setenv("VLLM_SR_GATEWAY", "extproc")
	t.Setenv("VLLM_SR_PORT_OFFSET", "0")
	data := []byte("listeners:\n  - port: 18899\n")
	target, err := resolveDynamicEnvoyTarget("https://custom-gateway:18443", data)
	if err != nil || target.String() != "https://custom-gateway:18899" {
		t.Fatalf("target = %v, err = %v, want https://custom-gateway:18899", target, err)
	}
}

func TestResolveDynamicEnvoyTargetFollowsManagedListenerPort(t *testing.T) {
	data := []byte("version: v0.5\nlisteners:\n  - name: public\n    address: 0.0.0.0\n    port: 9999\n")
	t.Setenv("VLLM_SR_ENVOY_CONTAINER_NAME", "demo-envoy")
	target, err := resolveDynamicEnvoyTarget("http://demo-envoy:8899", data)
	if err != nil || target.String() != "http://demo-envoy:9999" {
		t.Fatalf("target=%v err=%v", target, err)
	}
}

func TestResolveDynamicEnvoyTargetAppliesHostPortOffset(t *testing.T) {
	data := []byte("version: v0.5\nlisteners:\n  - name: public\n    address: 0.0.0.0\n    port: 9999\n")
	t.Setenv("VLLM_SR_ENVOY_CONTAINER_NAME", "demo-envoy")
	t.Setenv("VLLM_SR_PORT_OFFSET", "100")
	target, err := resolveDynamicEnvoyTarget("http://127.0.0.1:8899", data)
	if err != nil || target.String() != "http://127.0.0.1:10099" {
		t.Fatalf("target=%v err=%v", target, err)
	}
}

// A standalone stack's Playground dials the Router container inside the stack
// network, where the listener keeps its configured port; the offset applies
// only to host publication.
func TestResolveDynamicEnvoyTargetSkipsOffsetForManagedRouter(t *testing.T) {
	t.Setenv("VLLM_SR_GATEWAY", "standalone")
	cases := []struct {
		name, stack, routerName, target, want string
	}{
		{"default stack", "", "", "http://vllm-sr-router-container:8899", "http://vllm-sr-router-container:9999"},
		{"named stack", "lane-a", "", "http://lane-a-vllm-sr-router-container:8899", "http://lane-a-vllm-sr-router-container:9999"},
		{"normalized stack", " lab a ", "", "http://lab-a-vllm-sr-router-container:8899", "http://lab-a-vllm-sr-router-container:9999"},
		{"explicit container name", "", "demo-router", "http://demo-router:8899", "http://demo-router:9999"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			data := []byte("version: v0.5\nlisteners:\n  - name: public\n    address: 0.0.0.0\n    port: 9999\n")
			t.Setenv("VLLM_SR_STACK_NAME", tc.stack)
			t.Setenv("VLLM_SR_ROUTER_CONTAINER_NAME", tc.routerName)
			t.Setenv("VLLM_SR_ENVOY_CONTAINER_NAME", "")
			t.Setenv("VLLM_SR_PORT_OFFSET", "100")
			target, err := resolveDynamicEnvoyTarget(tc.target, data)
			if err != nil || target.String() != tc.want {
				t.Fatalf("target=%v err=%v", target, err)
			}
		})
	}
}

// A Kubernetes ConfigMap directory mount (configMap.liveReload) exposes the
// config as a symlink. Playground must follow it, mirroring the Router's
// loader (config/loader.go, #7789).
func TestReadDynamicRuntimeConfigFollowsConfigMapSymlink(t *testing.T) {
	dir := t.TempDir()
	real := filepath.Join(dir, "config.yaml")
	want := []byte("version: v0.5\nlisteners:\n  - port: 8899\n")
	if err := os.WriteFile(real, want, 0o600); err != nil {
		t.Fatal(err)
	}
	link := filepath.Join(dir, "config-live")
	if err := os.Symlink(real, link); err != nil {
		t.Fatal(err)
	}
	got, err := readDynamicRuntimeConfig(link)
	if err != nil {
		t.Fatalf("readDynamicRuntimeConfig(symlink) returned error: %v", err)
	}
	if string(got) != string(want) {
		t.Fatalf("read config = %q, want %q", got, want)
	}
}

func TestReadDynamicRuntimeConfigRejectsMissingFile(t *testing.T) {
	_, err := readDynamicRuntimeConfig(filepath.Join(t.TempDir(), "does-not-exist.yaml"))
	if !errors.Is(err, errRuntimeConfigUnavailable) {
		t.Fatalf("err = %v, want runtime config unavailable", err)
	}
}

func TestReadDynamicRuntimeConfigRejectsOversizedFile(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "config.yaml")
	if err := os.WriteFile(path, make([]byte, maxDynamicEnvoyConfigBytes+1), 0o600); err != nil {
		t.Fatal(err)
	}
	_, err := readDynamicRuntimeConfig(path)
	if !errors.Is(err, errRuntimeConfigUnavailable) {
		t.Fatalf("err = %v, want runtime config unavailable", err)
	}
}

func TestReadDynamicRuntimeConfigRejectsSymlinkToMissingFile(t *testing.T) {
	dir := t.TempDir()
	link := filepath.Join(dir, "config-live")
	if err := os.Symlink(filepath.Join(dir, "missing.yaml"), link); err != nil {
		t.Fatal(err)
	}
	_, err := readDynamicRuntimeConfig(link)
	if !errors.Is(err, errRuntimeConfigUnavailable) {
		t.Fatalf("err = %v, want runtime config unavailable", err)
	}
}
