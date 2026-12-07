#!/usr/bin/env bash
# Run the TLA+ models under specs/ with TLC and verify each case's expected
# outcome. The two "-buggy" configurations must reproduce an invariant
# violation; every other configuration must model-check cleanly.
#
# TLA2TOOLS_JAR may point at an existing tla2tools.jar. Otherwise the jar is
# downloaded once into ~/.cache/tla2tools.
set -uo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
specs="$here/specs"
outdir="$here/tlc-output"
jar="${TLA2TOOLS_JAR:-$HOME/.cache/tla2tools/tla2tools.jar}"
version="${TLA2TOOLS_VERSION:-v1.8.0}"

if [[ ! -f "$jar" ]]; then
  mkdir -p "$(dirname "$jar")"
  echo "Downloading tla2tools.jar ($version) ..."
  curl -fsSL --retry 3 -o "$jar" \
    "https://github.com/tlaplus/tlaplus/releases/download/$version/tla2tools.jar"
fi

mkdir -p "$outdir"

failures=0
run_case() {
  local spec="$1" cfg="$2" expect="$3" label="$4"
  local log="$outdir/${spec}-${cfg%.cfg}.txt"
  echo "== $label ($spec / $cfg, expect $expect) =="
  java -cp "$jar" tlc2.TLC -deadlock -workers 1 \
    -config "$specs/$cfg" "$specs/$spec" >"$log" 2>&1

  local ok=0
  case "$expect" in
    pass)
      grep -q "No error has been found" "$log" && ok=1
      ;;
    fail)
      grep -q "is violated" "$log" && ok=1
      ;;
  esac

  if [[ $ok -eq 1 ]]; then
    echo "   OK"
  else
    echo "   UNEXPECTED RESULT (see $log)"
    tail -20 "$log" | sed 's/^/   /'
    failures=$((failures + 1))
  fi
}

run_case CircuitBreaker.tla    CircuitBreaker-buggy.cfg    fail "shipped code reproduces late-success close"
run_case CircuitBreaker.tla    CircuitBreaker-fixed.cfg    pass "fix keeps an open breaker open"
run_case OutlierEjection.tla   OutlierEjection-buggy.cfg   fail "shipped code refuses the first ejection"
run_case OutlierEjection.tla   OutlierEjection-fixed.cfg   pass "fix always ejects at least one host"
run_case SingleflightLease.tla SingleflightLease.cfg       pass "singleflight lease safety"
run_case SpendBudget.tla       SpendBudget.cfg             pass "reservation ledger safety"
run_case WorkflowClaim.tla     WorkflowClaim.cfg           pass "durable claim fencing"

if [[ $failures -ne 0 ]]; then
  echo
  echo "$failures case(s) did not match the expected outcome."
  exit 1
fi

echo
echo "All TLA+ cases matched their expected outcome. Logs: $outdir"
