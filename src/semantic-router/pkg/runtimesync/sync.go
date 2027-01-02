// Package runtimesync defines the Python runtime configuration sync protocol.
package runtimesync

import (
	"fmt"
	"strings"
)

// AlgorithmEnv names the optional algorithm override read by the sync script.
const AlgorithmEnv = "VLLM_SR_ALGORITHM_OVERRIDE"

// PythonScript builds the python -c argument that prints the effective config path.
func PythonScript(cliRoot string, configPath string) string {
	return fmt.Sprintf(`
import os
import sys
from pathlib import Path

sys.path.insert(0, %q)

from cli.commands.runtime_support import sync_runtime_config

config_path = Path(%q)
algorithm = (os.getenv(%q) or "").strip() or None
effective = sync_runtime_config(config_path, algorithm=algorithm)
print(str(effective))
`, cliRoot, configPath, AlgorithmEnv)
}

// ParseOutput returns the last nonblank line, or fallback for empty output.
func ParseOutput(output string, fallback string) string {
	trimmed := strings.TrimSpace(output)
	if trimmed == "" {
		return fallback
	}

	lines := strings.Split(trimmed, "\n")
	return strings.TrimSpace(lines[len(lines)-1])
}
