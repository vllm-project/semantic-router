#!/usr/bin/env bash
# Record a small diagnostic after every benchmark group and sample host
# resources while the groups run. A runner disconnect cannot upload what this
# process never wrote; the caller still treats a missing group as failure.
set -euo pipefail

usage() {
  echo "usage: benchmark-progress.sh OUTPUT_DIR GROUP -- COMMAND..." >&2
  exit 2
}

if (($# < 4)) || [[ "$3" != "--" ]]; then
  usage
fi

output_dir="$1"
group="$2"
shift 3
if [[ ! "$group" =~ ^[A-Za-z0-9._-]+$ ]]; then
  echo "Invalid benchmark group name: $group" >&2
  exit 2
fi

mkdir -p "$output_dir/groups"
checkpoint="$output_dir/groups/$group.txt"
progress="$output_dir/progress.jsonl"
resources="$output_dir/resources.jsonl"
interval="${PERF_RESOURCE_INTERVAL_SECONDS:-30}"
if [[ ! "$interval" =~ ^[1-9][0-9]*$ ]]; then
  echo "PERF_RESOURCE_INTERVAL_SECONDS must be a positive integer" >&2
  exit 2
fi

append_json() {
  python3 - "$@" <<'PY'
import json
import sys

path, payload = sys.argv[1], sys.argv[2]
with open(path, "a", encoding="utf-8") as handle:
    handle.write(payload if payload.endswith("\n") else payload + "\n")
    handle.flush()
PY
}

sample_resources() {
  local payload
  payload="$(python3 - "$group" "$interval" <<'PY'
import json
import os
import sys
import time

group, interval = sys.argv[1], int(sys.argv[2])
meminfo = {}
try:
    with open("/proc/meminfo", encoding="utf-8") as handle:
        for line in handle:
            key, value = line.split(":", 1)
            meminfo[key] = int(value.strip().split()[0])
except OSError:
    meminfo = {}
oom = None
try:
    with open("/proc/vmstat", encoding="utf-8") as handle:
        for line in handle:
            key, value = line.split(None, 1)
            if key == "oom_kill":
                oom = int(value)
except (OSError, ValueError):
    oom = None
sample = {
    "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    "group": group,
    "interval_seconds": interval,
    "available_kib": meminfo.get("MemAvailable"),
    "free_kib": meminfo.get("MemFree"),
    "oom_kill": oom,
}
try:
    sample["load_average"] = list(os.getloadavg())
except (AttributeError, OSError):
    sample["load_average"] = None
print(json.dumps(sample, separators=(",", ":")))
PY
)"
  append_json "$resources" "$payload"
}

record_progress() {
  local phase="$1"
  local status="${2:-}"
  python3 - "$progress" "$group" "$phase" "$status" "$started" "$checkpoint" <<'PY'
import json
import pathlib
import sys
import time

path, group, phase, status, started, checkpoint = sys.argv[1:]
names = []
text_path = pathlib.Path(checkpoint)
if text_path.exists():
    text = text_path.read_text(encoding="utf-8", errors="replace")
    for line in text.splitlines():
        fields = line.split()
        if fields and fields[0].startswith("Benchmark") and "ns/op" in fields:
            names.append(fields[0].rsplit("-", 1)[0])
record = {
    "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    "group": group,
    "phase": phase,
    "started": started,
    "benchmarks": names,
    "checkpoint": checkpoint,
}
if status != "":
    record["status"] = int(status)
    record["finished"] = record["time"]
with open(path, "a", encoding="utf-8") as handle:
    handle.write(json.dumps(record, separators=(",", ":")) + "\n")
    handle.flush()
PY
}

stop_sampler() {
  if [[ -z "${sampler_pid:-}" ]]; then
    return 0
  fi
  # Kill the process group. A direct child sleep is not stopped by signalling
  # only its parent, and waiting out the sample interval would stall the group.
  kill -- -"$sampler_pid" >/dev/null 2>&1 || kill "$sampler_pid" >/dev/null 2>&1 || true
  wait "$sampler_pid" >/dev/null 2>&1 || true
  sampler_pid=""
}

finish() {
  local status="$1"
  stop_sampler
  # A failed group is still diagnostic evidence. Never let the recorder hide
  # the benchmark command's own status.
  record_progress "finished" "$status" || true
  exit "$status"
}

started="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
: >"$checkpoint"
record_progress "running" ""
sample_resources
# Own a process group so the sampler and its interval sleep stop together.
# Waiting out a 30s sleep would stall the next benchmark group.
set -m
(
  while true; do
    sleep "$interval"
    sample_resources || true
  done
) &
sampler_pid=$!
set +m

set +e
"$@" > >(tee -a "$checkpoint") 2>&1
status=$?
set -e
finish "$status"
