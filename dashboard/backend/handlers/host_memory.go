package handlers

import (
	"bufio"
	"log"
	"os"
	"path"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
)

// hostMemoryBytes reports the memory the dashboard's container runtime can
// use: the smaller of the cgroup limit and the kernel's MemTotal. Under Docker
// Desktop MemTotal is the Docker VM's memory. It returns 0 when neither is
// readable, such as outside Linux.
func hostMemoryBytes() int64 {
	return hostMemoryBytesAt("/")
}

func hostMemoryBytesAt(root string) int64 {
	smallest := readMemTotal(filepath.Join(root, "proc/meminfo"))
	for _, path := range hostCgroupLimitPaths(root) {
		value := readCgroupLimit(path)
		if value > 0 && (smallest == 0 || value < smallest) {
			smallest = value
		}
	}
	return smallest
}

func hostCgroupLimitPaths(root string) []string {
	cgroupRoot := filepath.Join(root, "sys/fs/cgroup")
	paths := []string{
		filepath.Join(cgroupRoot, "memory.max"),
		filepath.Join(cgroupRoot, "memory/memory.limit_in_bytes"),
	}
	data, err := os.ReadFile(filepath.Join(root, "proc/self/cgroup"))
	if err != nil {
		if !os.IsNotExist(err) {
			log.Printf("process cgroup read failed: %v", err)
		}
		return paths
	}
	for _, line := range strings.Split(strings.TrimSpace(string(data)), "\n") {
		fields := strings.SplitN(line, ":", 3)
		if len(fields) != 3 {
			log.Printf("invalid process cgroup membership")
			continue
		}
		base, filename := cgroupRoot, "memory.max"
		if slices.Contains(strings.Split(fields[1], ","), "memory") {
			base, filename = filepath.Join(cgroupRoot, "memory"), "memory.limit_in_bytes"
		} else if fields[0] != "0" || fields[1] != "" {
			continue
		}
		relative := strings.TrimPrefix(fields[2], "/")
		if !path.IsAbs(fields[2]) || (relative != "" && !filepath.IsLocal(relative)) {
			log.Printf("ignoring invalid process cgroup path %q", fields[2])
			continue
		}
		for directory := filepath.Join(base, relative); directory != base; directory = filepath.Dir(directory) {
			paths = append(paths, filepath.Join(directory, filename))
		}
	}
	return paths
}

// readCgroupLimit returns 0 for a missing file or an unlimited cgroup ("max").
// A cgroup v1 "unlimited" value is a huge number that MemTotal undercuts.
func readCgroupLimit(path string) int64 {
	data, err := os.ReadFile(path)
	if err != nil {
		return 0
	}
	value, err := strconv.ParseInt(strings.TrimSpace(string(data)), 10, 64)
	if err != nil || value <= 0 {
		return 0
	}
	return value
}

func readMemTotal(path string) int64 {
	file, err := os.Open(path)
	if err != nil {
		return 0
	}
	defer file.Close()
	scanner := bufio.NewScanner(file)
	for scanner.Scan() {
		fields := strings.Fields(scanner.Text())
		if len(fields) < 2 || fields[0] != "MemTotal:" {
			continue
		}
		kib, err := strconv.ParseInt(fields[1], 10, 64)
		if err != nil || kib <= 0 {
			return 0
		}
		return kib * 1024
	}
	return 0
}
