package extproc

import (
	"path/filepath"
	"testing"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
)

// The reload of a document the management API wrote activates the parse the
// API handed over, without parsing the document again; the reload of a
// document nobody handed over parses it.
func TestFileReloadActivatesTheParseHandedOverForItsDocument(t *testing.T) {
	server, registry, path := newLifecycleTestServer(t)
	stubPassingReload(t)
	parses := 0
	parseReloadConfigBytes = func(contents []byte, _ string) (*config.RouterConfig, error) {
		parses++
		return &config.RouterConfig{DocumentHash: documentDigest(contents)}, nil
	}

	handedOver := &config.RouterConfig{}
	writeReloadTestDocument(t, path, "pushed", handedOver)
	revision, err := readConfigFileRevision(path)
	if err != nil {
		t.Fatal(err)
	}
	registry.OfferParsedConfig(revision.path, revision.digest(), handedOver)
	if err = server.reloadRouterFromFileRevision(path, &revision); err != nil {
		t.Fatalf("reload of the pushed document: %v", err)
	}
	if parses != 0 || server.service.GetRouter().Config != handedOver {
		t.Fatalf("parses = %d, serving the handed-over parse = %v; want 0 parses, serving it",
			parses, server.service.GetRouter().Config == handedOver)
	}

	writeReloadTestDocument(t, path, "edited", &config.RouterConfig{})
	revision, err = readConfigFileRevision(path)
	if err != nil {
		t.Fatal(err)
	}
	if err = server.reloadRouterFromFileRevision(path, &revision); err != nil {
		t.Fatalf("reload of the edited document: %v", err)
	}
	if got := string(server.service.Snapshot().Document()); parses != 1 || got != "edited" {
		t.Fatalf("parses = %d, serving %q; want 1 parse, serving the edited document", parses, got)
	}
}

// The watcher reloads a plain config file without a sampled revision; that
// reload too activates the parse handed over for the document it reads.
func TestPlainFileReloadActivatesTheParseHandedOverForItsDocument(t *testing.T) {
	server, registry, path := newLifecycleTestServer(t)
	stubPassingReload(t)
	parses := 0
	parseReloadConfig = func(path string) (*config.RouterConfig, error) {
		parses++
		return config.Parse(path)
	}

	handedOver := &config.RouterConfig{}
	writeReloadTestDocument(t, path, "pushed", handedOver)
	resolved, err := filepath.EvalSymlinks(path)
	if err != nil {
		t.Fatal(err)
	}
	registry.OfferParsedConfig(resolved, handedOver.DocumentHash, handedOver)
	if err = server.reloadRouterFromFile(path); err != nil {
		t.Fatalf("reload of the pushed document: %v", err)
	}
	if parses != 0 || server.service.GetRouter().Config != handedOver {
		t.Fatalf("parses = %d, serving the handed-over parse = %v; want 0 parses, serving it",
			parses, server.service.GetRouter().Config == handedOver)
	}
}

// A parse handed over for another document, such as a write the file's latest
// revision superseded, is not activated and does not outlive the reload.
func TestFileReloadParsesADocumentWhoseHandedOverParseIsAnother(t *testing.T) {
	server, registry, path := newLifecycleTestServer(t)
	stubPassingReload(t)
	parses := 0
	parseReloadConfigBytes = func(contents []byte, _ string) (*config.RouterConfig, error) {
		parses++
		return &config.RouterConfig{DocumentHash: documentDigest(contents)}, nil
	}

	writeReloadTestDocument(t, path, "edited", &config.RouterConfig{})
	revision, err := readConfigFileRevision(path)
	if err != nil {
		t.Fatal(err)
	}
	superseded := &config.RouterConfig{DocumentHash: documentDigest([]byte("pushed"))}
	registry.OfferParsedConfig(revision.path, superseded.DocumentHash, superseded)
	if err = server.reloadRouterFromFileRevision(path, &revision); err != nil {
		t.Fatalf("reload: %v", err)
	}
	if got := string(server.service.Snapshot().Document()); parses != 1 || got != "edited" {
		t.Fatalf("parses = %d, serving %q; want 1 parse, serving the edited document", parses, got)
	}
	if registry.TakeParsedConfig(revision.path, superseded.DocumentHash) != nil {
		t.Fatal("the superseded parse outlived the reload")
	}
}
