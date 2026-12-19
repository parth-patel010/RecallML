#!/usr/bin/env bash
# Regenerate EVERYTHING from scratch: data -> tests -> experiments -> tables/figures -> paper PDF.
#   ./run_all.sh            full benchmark (5 seeds, ~1-1.5 h on 4 CPU threads) + hardened-path rerun (~35 min;
#                           SKIP_DISCRETE=1 keeps the existing results/raw_discrete)
#                           + stronger attacks (~1.5 h; SKIP_ATTACKS=1 keeps results/raw_attacks)
#   QUICK=1 ./run_all.sh    1 seed smoke run into results/quick (paper is not rebuilt)
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONHASHSEED=0
echo "== [1/6] data";        ./fetch_data.sh
echo "== [2/6] unit tests";  python3 -m pytest -q tests
if [ "${QUICK:-0}" = "1" ]; then
  python3 experiments/run_experiments.py --seeds 0 --out results/quick
  python3 experiments/analyze.py --raw results/quick --summary results/quick/summary --gen results/quick/generated --fig results/quick/figures
  exit 0
fi
echo "== [3/6] experiments"
if [ -d results/raw ]; then rm -rf results/raw_prev && mv results/raw results/raw_prev; fi
python3 experiments/run_experiments.py --out results/raw
if [ -d results/raw_prev ]; then   # reproducibility check against the previous run (non-timing columns must match)
  python3 experiments/compare_runs.py results/raw_prev results/raw --tol 1e-4 | tee results/compare_prev_vs_new.txt
fi
# same benchmark on the hardened release path (exact discrete Gaussian; public seeds; paper Appendix C), ~35 min
if [ "${SKIP_DISCRETE:-0}" != "1" ]; then python3 experiments/run_experiments.py --sampler discrete --out results/raw_discrete; fi
# stronger attacks: online LiRA with 64 shadows + difference attack (paper Appendix D), ~1.5 h on 8 cores as 3
# parallel per-dataset jobs; SKIP_ATTACKS=1 keeps the existing results/raw_attacks
if [ "${SKIP_ATTACKS:-0}" != "1" ]; then
  rm -rf results/raw_attacks
  for d in adult creditcard housing; do
    OPENBLAS_NUM_THREADS=2 python3 experiments/strong_attacks.py --datasets $d --shadows 64 --out results/raw_attacks/part_$d &
  done
  wait
  python3 experiments/strong_attacks.py --merge results/raw_attacks
fi
echo "== [4/6] analysis";    rm -rf results/summary paper/generated figures && python3 experiments/privacy_accounting.py && python3 experiments/analyze.py && python3 experiments/update_readme.py
echo "== [5/6] paper";       ( cd paper && { command -v tectonic >/dev/null && T=tectonic || T=../tools/tectonic; } && "$T" -X compile recallml.tex --keep-logs >/dev/null && echo "built paper/recallml.pdf" )
echo "== [6/6] checks";      python3 experiments/check_paper.py
