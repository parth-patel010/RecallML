#!/usr/bin/env bash
# The GPU half of the benchmark on a rented Ubuntu server (one NVIDIA GPU with 40 GB or more, 60 GB of free disk).
# Usage, from the repository root:  bash benchmarks/rag_deletion/run_gpu.sh
# First a two-minute test, then both experiments side by side for at most HOURS (default 2.2). Safe to run again: it
# continues where it stopped. Everything worth keeping ends up in recallml-results.tar.gz.
set -euo pipefail
cd "$(dirname "$0")/../.."
HOURS=${HOURS:-2.2}
O=runs/rag
mkdir -p $O
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || { echo "No working NVIDIA driver on this server"; exit 1; }
if [ ! -x .venv/bin/pip ]; then
  python3 -m venv .venv 2>/dev/null || { sudo apt-get update -qq && sudo apt-get install -y -qq python3-venv && python3 -m venv .venv; }
fi
.venv/bin/pip install -q -e ".[llm]" "transformers>=4.56"
.venv/bin/python -c 'import torch, sys; sys.exit(0 if torch.cuda.is_available() else "PyTorch cannot use the GPU (driver too old?)")'
.venv/bin/pip freeze > $O/packages.txt
export HF_HUB_DISABLE_PROGRESS_BARS=1 TRANSFORMERS_VERBOSITY=error TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
gpu="nice .venv/bin/python benchmarks/rag_deletion/gpu.py"

if [ ! -f $O/test/passed ]; then
  echo "== quick test"
  rm -rf $O/test
  $gpu known --out $O/test --work $O/test/work --small 64 --seeds 1 --clean-seeds 1 --epochs 1 --max-epochs 1
  $gpu published --out $O/test --work $O/test/work --small 40 --limit 3
  touch $O/test/passed
fi

echo "== full run, at most $HOURS hours; progress is in $O/*.log"
pack() {  # tar reports 1 when a log grows while it is read
  tar czf .results.tmp $O/models $O/*.log $O/packages.txt $(ls -d $O/report 2>/dev/null) 2>/dev/null || [ $? -eq 1 ]
  mv .results.tmp recallml-results.tar.gz
}
end=$(awk "BEGIN {print int($(date +%s) + 3600 * $HOURS)}")
keep_going() {  # finished models are saved, so after a crash start again, a few times
  local left try
  for try in 1 2 3 4 5 6; do
    left=$(awk "BEGIN {print ($end - $(date +%s)) / 3600}")
    $gpu "$1" --hours "$left" --out $O/models --work $O/work >> "$O/$1.log" 2>&1 && return 0
    echo "$(date +%H:%M)  $1 stopped (attempt $try), see $O/$1.log"
    sleep 5
  done
  return 1
}
keep_going known & k=$!
keep_going published & p=$!
while kill -0 $k 2>/dev/null || kill -0 $p 2>/dev/null; do
  sleep 60
  pack
  echo "$(date +%H:%M)  known-answer models: $(ls $O/models/known/*.npz 2>/dev/null | wc -l)   published models: $(ls $O/models/published/*.npz 2>/dev/null | wc -l)   $(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader)"
done
code=0; wait $k || code=1; wait $p || code=1
.venv/bin/python benchmarks/rag_deletion/report.py --models $O/models --stores benchmarks/rag_deletion/results --out $O/report || true
pack
[ $code -eq 0 ] && echo "ALL DONE: copy recallml-results.tar.gz before you destroy the server" \
  || { echo "ONE PART FAILED: see the end of $O/known.log and $O/published.log"; tail -n 5 $O/known.log $O/published.log; exit 1; }
