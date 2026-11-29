package handlers

import (
	"os"
	"path/filepath"
	"testing"
)

func writeHostFile(t *testing.T, root, name, content string) {
	t.Helper()
	path := filepath.Join(root, name)
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, []byte(content), 0o600); err != nil {
		t.Fatal(err)
	}
}

const meminfo8GiB = "MemTotal:        8074240 kB\nMemFree:         1000000 kB\n"

func TestHostMemoryBytes(t *testing.T) {
	t.Parallel()
	cases := []struct {
		name  string
		files map[string]string
		want  int64
	}{
		{"nothing readable", nil, 0},
		{"meminfo only", map[string]string{"proc/meminfo": meminfo8GiB}, 8074240 * 1024},
		{
			"unlimited cgroup v2 keeps MemTotal",
			map[string]string{"proc/meminfo": meminfo8GiB, "sys/fs/cgroup/memory.max": "max\n"},
			8074240 * 1024,
		},
		{
			"cgroup v2 limit below MemTotal wins",
			map[string]string{"proc/meminfo": meminfo8GiB, "sys/fs/cgroup/memory.max": "4294967296\n"},
			4294967296,
		},
		{
			"cgroup v1 unlimited sentinel is undercut by MemTotal",
			map[string]string{
				"proc/meminfo": meminfo8GiB,
				"sys/fs/cgroup/memory/memory.limit_in_bytes": "9223372036854771712\n",
			},
			8074240 * 1024,
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			root := t.TempDir()
			for name, content := range tc.files {
				writeHostFile(t, root, name, content)
			}
			if got := hostMemoryBytesAt(root); got != tc.want {
				t.Fatalf("hostMemoryBytesAt() = %d, want %d", got, tc.want)
			}
		})
	}
}

func TestHostMemoryNestedCgroups(t *testing.T) {
	t.Parallel()
	cases := []struct {
		name       string
		membership string
		files      map[string]string
		want       int64
	}{
		{
			name:       "v2 process limit",
			membership: "0::/pod/router\n",
			files:      map[string]string{"sys/fs/cgroup/pod/router/memory.max": "8268021760\n"},
			want:       8268021760,
		},
		{
			name:       "v2 ancestor limit",
			membership: "0::/pod/router\n",
			files: map[string]string{
				"sys/fs/cgroup/pod/router/memory.max": "max\n",
				"sys/fs/cgroup/pod/memory.max":        "4294967296\n",
			},
			want: 4294967296,
		},
		{
			name:       "v1 process limit",
			membership: "5:cpu:/other\n7:memory:/pod/router\n",
			files: map[string]string{
				"sys/fs/cgroup/memory/pod/router/memory.limit_in_bytes": "8268021760\n",
				"sys/fs/cgroup/memory/other/memory.limit_in_bytes":      "1073741824\n",
			},
			want: 8268021760,
		},
		{
			name:       "v1 shared-controller ancestor limit",
			membership: "7:cpu,memory:/pod/router\n",
			files: map[string]string{
				"sys/fs/cgroup/memory/pod/router/memory.limit_in_bytes": "8268021760\n",
				"sys/fs/cgroup/memory/pod/memory.limit_in_bytes":        "4294967296\n",
			},
			want: 4294967296,
		},
		{
			name:       "ignore paths outside the hierarchy",
			membership: "0::/../../outside\n",
			files:      map[string]string{"sys/outside/memory.max": "1073741824\n"},
			want:       17179869184,
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			root := t.TempDir()
			writeHostFile(t, root, "proc/meminfo", "MemTotal: 16777216 kB\n")
			writeHostFile(t, root, "proc/self/cgroup", tc.membership)
			writeHostFile(t, root, "sys/fs/cgroup/memory.max", "max\n")
			writeHostFile(t, root, "sys/fs/cgroup/memory/memory.limit_in_bytes", "9223372036854771712\n")
			for name, content := range tc.files {
				writeHostFile(t, root, name, content)
			}
			got := hostMemoryBytesAt(root)
			t.Logf("membership=%q memory_bytes=%d", tc.membership, got)
			if got != tc.want {
				t.Fatalf("hostMemoryBytesAt() = %d, want %d", got, tc.want)
			}
		})
	}
}
