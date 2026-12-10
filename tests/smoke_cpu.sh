#!/usr/bin/env bash
# End-to-end smoke test on a tiny synthetic dataset, on CPU (or GPU if present), ~10 minutes.
# Exercises the real nnU-Net CLI: plan/preprocess, split, train (+ final validation), evaluate,
# cost, robustness, analyze. Numbers are meaningless; it only proves the pipeline runs.
#   WORK=/tmp/snn-smoke tests/smoke_cpu.sh
set -euo pipefail
cd "$(dirname "$0")/.."
export WORK="${WORK:-/tmp/nnunet-vs-snn-smoke}"
rm -rf "$WORK"
export SNNSEG_RESULTS="$WORK/results"
source scripts/env.sh
python -c "import torch; print('cuda' if torch.cuda.is_available() else 'cpu')" | grep -q cuda || export SNNSEG_DEVICE=cpu

python tests/make_synthetic_dataset.py 12
nnUNetv2_plan_and_preprocess -d 1 -c 2d -np 2 --verify_dataset_integrity > "$WORK/plan.log" 2>&1 || { tail -40 "$WORK/plan.log"; exit 1; }
python scripts/make_split.py

export SNNSEG_EPOCHS=1 SNNSEG_ITERS=3 SNNSEG_VAL_ITERS=1 SNNSEG_BATCH_SIZE=4
for m in nnunet2d ann_twin snn_lif_t4 snn_lif_t2; do
  bash scripts/train.sh "$m" > "$WORK/train_$m.log" 2>&1 || { tail -40 "$WORK/train_$m.log"; exit 1; }
  echo "trained $m"
done
python scripts/evaluate.py --workers 2
python scripts/cost.py --n_cases 2 --latency_reps 2
python scripts/robustness.py --n_cases 2 --models nnunet2d snn_lif_t4 --hd95
python scripts/analyze.py
echo "SMOKE TEST PASSED. Report: $SNNSEG_RESULTS/report.md"
