#!/usr/bin/env bash
# Second GPU round on a rented Ubuntu server (one NVIDIA GPU with 80 GB, 100 GB of free disk).
# Usage, from the repository root:  bash benchmarks/rag_deletion/run_gpu2.sh
# A short test of every part first, then the parts for at most HOURS (default 4) in total. Safe to run again: it continues
# where it stopped. Everything worth keeping ends up in recallml-results2.tar.gz.
set -euo pipefail
cd "$(dirname "$0")/../.."
HOURS=${HOURS:-4}
O=runs/rag
mkdir -p $O
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || { echo "No working NVIDIA driver on this server"; exit 1; }
if [ ! -x .venv/bin/pip ]; then
  python3 -m venv .venv 2>/dev/null || { sudo apt-get update -qq && sudo apt-get install -y -qq python3-venv && python3 -m venv .venv; }
fi
.venv/bin/pip install -q -e ".[llm]" "transformers>=4.56"
.venv/bin/python -c 'import torch, sys; sys.exit(0 if torch.cuda.is_available() else "PyTorch cannot use the GPU (driver too old?)")'
.venv/bin/pip freeze > $O/packages2.txt
export HF_HUB_DISABLE_PROGRESS_BARS=1 TRANSFORMERS_VERBOSITY=error TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
run="nice .venv/bin/python benchmarks/rag_deletion/followup.py"

if [ ! -f $O/test2/passed ]; then
  echo "== quick test"
  rm -rf $O/test2
  $run fresh --out $O/test2 --work $O/test2/work --small 32 --seeds 1 --clean-seeds 2 --epochs 1 --news-epochs 1
  $run attacks --out $O/test2 --work $O/test2/work --small 40 --limit 3
  $run system --out $O/test2 --work $O/test2/work --small 20
  touch $O/test2/passed
fi

pack() {  # tar reports 1 when a log grows while it is read
  tar czf .results2.tmp $(ls -d $O/round2 $O/*2.log $O/packages2.txt $O/report2 2>/dev/null) 2>/dev/null || [ $? -eq 1 ]
  mv .results2.tmp recallml-results2.tar.gz
}
count() { find "$O/round2/$1" -type f \( -name '*.npz' -o -name 'model_*.jsonl' \) 2>/dev/null | wc -l; }
end=$(awk "BEGIN {print int($(date +%s) + 3600 * $HOURS)}")
keep_going() {  # finished models are saved, so after a crash start again, a few times
  local part=$1 left try
  for try in 1 2 3 4; do
    left=$(awk "BEGIN {print ($end - $(date +%s)) / 3600}")
    $run "$part" --hours "$left" --memory "$2" --out $O/round2 --work "$O/work2_$part" >> "$O/${part}2.log" 2>&1 && return 0
    echo "$(date +%H:%M)  $part stopped (attempt $try), see $O/${part}2.log"
    sleep 5
  done
  return 1
}
echo "== full run, at most $HOURS hours; progress is in $O/*2.log"
# the training and the published models side by side; the 8B models need most of the memory, so they come last and alone
keep_going fresh 0.5 & a=$!
( r=0; keep_going attacks 0.4 || r=1; keep_going system 0.4 || r=1; exit $r ) & b=$!
watch() {
  while kill -0 "$1" 2>/dev/null || kill -0 "$2" 2>/dev/null; do
    sleep 60
    pack
    echo "$(date +%H:%M)  new models: $(count fresh_tofu)+$(count fresh_news) of 42   attacks: $(count attacks) of 102   system: $(count system) of 6   larger models: $(count large) of 10"
  done
}
watch $a $b
code=0; wait $a || code=1; wait $b || code=1
keep_going large 1.0 & c=$!
watch $c $c
wait $c || code=1
.venv/bin/python benchmarks/rag_deletion/followup_report.py --scores $O/round2 --out $O/report2 || code=1
pack
[ $code -eq 0 ] && echo "ALL DONE: copy recallml-results2.tar.gz before you destroy the server" \
  || { echo "ONE PART FAILED: see the end of the logs"; tail -n 5 $O/*2.log; exit 1; }
