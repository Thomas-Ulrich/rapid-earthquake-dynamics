#!/usr/bin/env bash

# SPDX-License-Identifier: MIT

set -euo pipefail

usage() {
  echo "Usage: $0 BATCHES [job1_log_file=logs/JOBID.fl33.out]"
  echo "Run from an event directory configured with mode: score_search."
}

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  usage
  exit 0
fi
if [[ ! "${1:-}" =~ ^[1-9][0-9]*$ ]] || (($# > 2)); then
  usage >&2
  exit 2
fi

workflow_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
export REDYN_SCORE_BATCHES=$1
args=(start_from=job1)
if (($# == 2)); then
  if [[ "$2" != job1_log_file=* || ! -s "${2#*=}" ]]; then
    echo "Supply an existing nonempty pseudo-static log as job1_log_file=PATH." >&2
    exit 2
  fi
  args=(start_from=job2 "$2")
fi

python - <<'PYTHON'
import yaml

with open("input_config.yaml") as config_file:
    config = yaml.safe_load(config_file)
if not isinstance(config, dict) or config.get("mode") != "score_search":
    raise SystemExit("Set mode: score_search in input_config.yaml before running.")
PYTHON

exec bash "$workflow_dir/run_full_workflow_supercomputer.sh" "${args[@]}"
