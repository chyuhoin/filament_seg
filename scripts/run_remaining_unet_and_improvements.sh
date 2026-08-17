#!/usr/bin/env bash
# Continue the configured training queue, optionally after an existing run ends.
#
# Typical unattended use:
#
#   caffeinate -dimsu ./scripts/run_remaining_unet_and_improvements.sh \
#     --wait-run runs/improvement_4_attention_unet
#
# Extra arguments are forwarded to train_experiment.py. For example:
#
#   ./scripts/run_remaining_unet_and_improvements.sh --epochs 1 --batch-size 1 --device cpu --no-predictions

set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_ROOT}"

if [[ -n "${PYTHON:-}" ]]; then
  python_bin="${PYTHON}"
elif [[ -x ".venv/bin/python" ]]; then
  python_bin=".venv/bin/python"
else
  python_bin="python"
fi

wait_run=""
poll_seconds=60
skip_done=1
train_args=()

configs=(
  "configs/baselines/unet.json"
  "configs/improvements/swin_unet.json"
  "configs/improvements/swin_unet_mae_finetune.json"
  "configs/improvements/mamba_unet.json"
  "configs/improvements/attention_unet.json"
  "configs/improvements/convnext_unet.json"
)

usage() {
  cat <<'USAGE'
Usage:
  scripts/run_remaining_unet_and_improvements.sh [options] [train_experiment.py options]

Options handled by this script:
  --wait-run RUN_DIR       Wait until RUN_DIR/summary.json exists before starting the queue.
  --poll-seconds SECONDS   Poll interval while waiting. Default: 60.
  --no-skip-done           Re-run configs even when runs/<experiment_name>/summary.json exists.
  -h, --help               Show this help.

All other arguments are forwarded to scripts/train_experiment.py.
USAGE
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --wait-run)
      wait_run="${2:?--wait-run requires a run directory}"
      shift 2
      ;;
    --poll-seconds)
      poll_seconds="${2:?--poll-seconds requires a value}"
      shift 2
      ;;
    --no-skip-done)
      skip_done=0
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      train_args+=("$1")
      shift
      ;;
  esac
done

mkdir -p runs/queue_logs
queue_log="runs/queue_logs/queue_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "${queue_log}") 2>&1

echo "Queue log: ${queue_log}"
echo "Python: ${python_bin}"

if [[ -n "${wait_run}" ]]; then
  wait_summary="${wait_run%/}/summary.json"
  echo "Waiting for ${wait_summary}"
  while [[ ! -f "${wait_summary}" ]]; do
    sleep "${poll_seconds}"
  done
  echo "Detected ${wait_summary}; starting queued training."
fi

experiment_name() {
  "${python_bin}" - "$1" <<'PY'
import json
import sys
from pathlib import Path

with Path(sys.argv[1]).open("r", encoding="utf-8") as f:
    print(json.load(f)["experiment_name"])
PY
}

for config in "${configs[@]}"; do
  name="$(experiment_name "${config}")"
  summary_path="runs/${name}/summary.json"
  if [[ "${skip_done}" == "1" && -f "${summary_path}" ]]; then
    echo "==> Skipping ${config}; ${summary_path} already exists."
    continue
  fi

  echo "==> Running ${config}"
  "${python_bin}" scripts/train_experiment.py --config "${config}" "${train_args[@]}"
done

echo "Training queue finished."
