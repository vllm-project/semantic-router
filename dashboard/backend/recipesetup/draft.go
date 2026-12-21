package recipesetup

import (
	"encoding/json"
	"errors"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"sync"
)

// draftFile is the setup's working state beside the Dashboard's config
// directory. It holds key references, never keys.
const draftFile = "recipe-setup/draft.json"

const maxDraftBytes = 4 << 20

// Draft is what the user has set up so far. Connections and test results are
// kept across recipes, so a source added once serves the next recipe too.
type Draft struct {
	Connections []Connection            `json:"connections"`
	Recipes     map[string]*RecipeDraft `json:"recipes,omitempty"`
	Tests       []TestResult            `json:"tests,omitempty"`
	// Activated is the selection the last activation served, for the
	// connect page once the setup has ended.
	Activated *Selection `json:"activated,omitempty"`
}

// RecipeDraft is one recipe's style and bindings.
type RecipeDraft struct {
	Style    string             `json:"style,omitempty"`
	Bindings map[string]Binding `json:"bindings,omitempty"`
}

// Connection is one source of models: a provider of the catalog at a base URL,
// with the reference to its key in the instance's key store.
type Connection struct {
	ID       string   `json:"id"`
	Name     string   `json:"name"`
	Provider string   `json:"provider"`
	BaseURL  string   `json:"base_url"`
	KeyFile  string   `json:"key_file,omitempty"`
	Models   []string `json:"models,omitempty"`
	// ModelContext is each listed model's context window, where the source
	// says it (vLLM's max_model_len, OpenRouter's context_length).
	ModelContext map[string]int `json:"model_context,omitempty"`
	ListedAt     string         `json:"listed_at,omitempty"`
	ListError    string         `json:"list_error,omitempty"`
}

// HasCredential reports whether the connection sends a key.
func (c Connection) HasCredential() bool { return c.KeyFile != "" }

// Binding puts a model of a connection in one slot.
type Binding struct {
	Connection string `json:"connection"`
	// Model is the model's id at the connection, as its API names it.
	Model string `json:"model"`
	// Catalog is the catalog card the model is, when it is one.
	Catalog   string     `json:"catalog,omitempty"`
	APIFormat string     `json:"api_format,omitempty"`
	Facts     ModelFacts `json:"facts"`
	// FactsFrom says where the facts came from: catalog, server, probe or
	// user.
	FactsFrom string `json:"facts_from,omitempty"`
}

// TestResult is the outcome of the test calls to one model of a connection in
// one API format.
type TestResult struct {
	Connection string        `json:"connection"`
	Model      string        `json:"model"`
	APIFormat  string        `json:"api_format"`
	OK         bool          `json:"ok"`
	At         string        `json:"at"`
	LatencyMS  int64         `json:"latency_ms"`
	Reply      ProbeOutcome  `json:"reply"`
	Tools      *ProbeOutcome `json:"tools,omitempty"`
	Image      *ProbeOutcome `json:"image,omitempty"`
	// ReplyModel and SelectedModel are who the reply says answered: its model
	// field and, from a vLLM-SR gateway, its x-vsr-selected-model header.
	ReplyModel    string `json:"reply_model,omitempty"`
	SelectedModel string `json:"selected_model,omitempty"`
}

// ProbeOutcome is one test call's verdict, said for a person.
type ProbeOutcome struct {
	OK      bool   `json:"ok"`
	Code    string `json:"code,omitempty"`
	Message string `json:"message,omitempty"`
}

// Connection returns the named connection.
func (d *Draft) Connection(id string) (*Connection, bool) {
	for i := range d.Connections {
		if d.Connections[i].ID == id {
			return &d.Connections[i], true
		}
	}
	return nil, false
}

// Recipe returns a recipe's draft, created on first use.
func (d *Draft) Recipe(recipe string) *RecipeDraft {
	if d.Recipes == nil {
		d.Recipes = map[string]*RecipeDraft{}
	}
	draft := d.Recipes[recipe]
	if draft == nil {
		draft = &RecipeDraft{}
		d.Recipes[recipe] = draft
	}
	if draft.Bindings == nil {
		draft.Bindings = map[string]Binding{}
	}
	return draft
}

// Test returns the latest result for a model of a connection in an API format.
func (d *Draft) Test(connection, model, apiFormat string) (TestResult, bool) {
	for _, result := range d.Tests {
		if result.Connection == connection && result.Model == model && result.APIFormat == apiFormat {
			return result, true
		}
	}
	return TestResult{}, false
}

// RecordTest keeps result as the latest for its model, connection and format.
func (d *Draft) RecordTest(result TestResult) {
	for i, existing := range d.Tests {
		if existing.Connection == result.Connection && existing.Model == result.Model && existing.APIFormat == result.APIFormat {
			d.Tests[i] = result
			return
		}
	}
	d.Tests = append(d.Tests, result)
}

// RemoveConnection drops a connection, its bindings and its test results, and
// returns it so the caller can remove its key.
func (d *Draft) RemoveConnection(id string) (Connection, bool) {
	index := -1
	for i, connection := range d.Connections {
		if connection.ID == id {
			index = i
			break
		}
	}
	if index < 0 {
		return Connection{}, false
	}
	removed := d.Connections[index]
	d.Connections = append(d.Connections[:index], d.Connections[index+1:]...)
	for _, recipe := range d.Recipes {
		for slot, binding := range recipe.Bindings {
			if binding.Connection == id {
				delete(recipe.Bindings, slot)
			}
		}
	}
	tests := d.Tests[:0]
	for _, result := range d.Tests {
		if result.Connection != id {
			tests = append(tests, result)
		}
	}
	d.Tests = tests
	return removed, true
}

var connectionIDPattern = regexp.MustCompile(`[^a-z0-9]+`)

// reservedConnectionID is the namespace of the names the Router publishes
// (vllm-sr/<recipe>, vllm-sr/auto); a connection's models are named
// <connection>/<model>, so no connection takes it.
const reservedConnectionID = "vllm-sr"

// NewConnectionID derives a short, unique id from a connection's name.
func (d *Draft) NewConnectionID(name string) string {
	base := strings.Trim(connectionIDPattern.ReplaceAllString(strings.ToLower(name), "-"), "-")
	if base == "" {
		base = "source"
	}
	if len(base) > 40 {
		base = strings.Trim(base[:40], "-")
	}
	if base == reservedConnectionID {
		base += "-source"
	}
	id := base
	for n := 2; ; n++ {
		if _, taken := d.Connection(id); !taken {
			return id
		}
		id = fmt.Sprintf("%s-%d", base, n)
	}
}

// Store keeps the draft in one owner-only file and serializes its updates.
type Store struct {
	path string
	mu   sync.Mutex
}

// NewStore keeps the draft under configDir.
func NewStore(configDir string) *Store {
	return &Store{path: filepath.Join(configDir, draftFile)}
}

// Load reads the draft; a missing file is an empty draft.
func (s *Store) Load() (Draft, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.read()
}

// Update applies change to the draft and writes it, or writes nothing when
// change fails.
func (s *Store) Update(change func(*Draft) error) (Draft, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	draft, err := s.read()
	if err != nil {
		return Draft{}, err
	}
	if err := change(&draft); err != nil {
		return Draft{}, err
	}
	return draft, s.write(draft)
}

func (s *Store) read() (Draft, error) {
	data, err := os.ReadFile(s.path)
	if errors.Is(err, fs.ErrNotExist) {
		return Draft{}, nil
	}
	if err != nil {
		return Draft{}, err
	}
	if len(data) > maxDraftBytes {
		return Draft{}, errors.New("recipe setup draft exceeds the size limit")
	}
	var draft Draft
	if err := json.Unmarshal(data, &draft); err != nil {
		return Draft{}, errors.New("recipe setup draft is not valid JSON")
	}
	return draft, nil
}

func (s *Store) write(draft Draft) error {
	data, err := json.MarshalIndent(draft, "", "  ")
	if err != nil {
		return err
	}
	if err = os.MkdirAll(filepath.Dir(s.path), 0o700); err != nil {
		return err
	}
	staged, err := os.CreateTemp(filepath.Dir(s.path), ".draft-*.json")
	if err != nil {
		return err
	}
	stagedPath := staged.Name()
	defer func() { _ = os.Remove(stagedPath) }()
	if err := staged.Chmod(0o600); err != nil {
		_ = staged.Close()
		return err
	}
	if _, err := staged.Write(data); err != nil {
		_ = staged.Close()
		return err
	}
	if err := staged.Sync(); err != nil {
		_ = staged.Close()
		return err
	}
	if err := staged.Close(); err != nil {
		return err
	}
	return os.Rename(stagedPath, s.path)
}
