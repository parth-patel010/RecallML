#!/usr/bin/env bash
# Validate `recallml audit-llm` on a rented Ubuntu GPU server: many runs on a small model for error rates, one on a larger one.
# Usage, from the repository root:  bash examples/gpu_validation.sh
# Safe to run again: it continues where it stopped. HOURS_SMALL and HOURS_LARGE cap the time spent on each model.
set -euo pipefail
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || { echo "No working NVIDIA driver on this server"; exit 1; }
if [ ! -x .venv/bin/pip ]; then
  python3 -m venv .venv 2>/dev/null || { sudo apt-get update -qq && sudo apt-get install -y -qq python3-venv && python3 -m venv .venv; }
fi
.venv/bin/pip install -q -e ".[llm]"
.venv/bin/python -c 'import torch, sys; sys.exit(0 if torch.cuda.is_available() else "PyTorch cannot use the GPU (driver too old?)")'

run() {  # hours, then arguments for validate_llm.py
  local h=$1 code=0; shift
  timeout "${h}h" .venv/bin/python -u examples/validate_llm.py "$@" || code=$?
  [ "$code" -eq 0 ] || [ "$code" -eq 124 ] || exit "$code"     # 124: time is up, finished audits are saved
}
run "${HOURS_SMALL:-2}" --model HuggingFaceTB/SmolLM2-135M --seeds 10 --out runs/gpu/smollm2_135m
run "${HOURS_LARGE:-1.5}" --model HuggingFaceTB/SmolLM2-1.7B --out runs/gpu/smollm2_1.7b
echo; echo "ALL DONE"; cat runs/gpu/*/results.md
