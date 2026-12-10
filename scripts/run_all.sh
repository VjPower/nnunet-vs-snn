#!/usr/bin/env bash
# Run the study in stages. Every stage is resumable; re-run the same command after a disconnect.
#
#   scripts/run_all.sh pilot       ~15 min: 2 short epochs per model, prints projected hours + peak memory
#   scripts/run_all.sh main        Idea 1: nnU-Net 2D + spiking U-Net (LIF, T=4)
#   scripts/run_all.sh control     ANN twin (same U-Net, no spikes)
#   scripts/run_all.sh report      evaluate + cost + analyze on whatever is trained
#   scripts/run_all.sh ablation    Phase 4: T = 1, 2, 8 and IF / PLIF neurons
#   scripts/run_all.sh robustness  Idea 2 on the trained models (optional, runs even if disabled in config)
#   scripts/run_all.sh all         main, control, report, ablation, report (+ robustness if enabled in config)
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/env.sh

models_in_group() {
  python - "$1" <<'EOF'
import sys
from snnseg.common import load_config
c = load_config()
print(" ".join(m for m, v in c["models"].items() if v["group"] == sys.argv[1]))
EOF
}

train_group() { for m in $(models_in_group "$1"); do bash scripts/train.sh "$m"; done; }

report() {
  python scripts/evaluate.py
  python scripts/cost.py
  python scripts/analyze.py
  echo "Report: $SNNSEG_RESULTS/report.md"
}

pilot() {
  # Separate results folder so pilot checkpoints never mix with the real runs.
  export nnUNet_results="$WORK/pilot_results" SNNSEG_RESULTS="$WORK/pilot_report"
  export SNNSEG_EPOCHS=2 SNNSEG_ITERS=${PILOT_ITERS:-40} SNNSEG_VAL_ITERS=5 SNNSEG_SKIP_FINAL_VAL=1
  rm -rf "$nnUNet_results"; mkdir -p "$WORK/logs"
  for m in nnunet2d ann_twin snn_lif_t4 snn_lif_t8; do bash scripts/train.sh "$m" > "$WORK/logs/pilot_$m.log" 2>&1 \
      || { echo "PILOT FAILED for $m, see $WORK/logs/pilot_$m.log"; tail -30 "$WORK/logs/pilot_$m.log"; exit 1; }; done
  python - <<'EOF'
import json, os
from snnseg.common import load_config, fold_dir
c = load_config()
total = 0
print(f"{'model':14s} {'batch':>5s} {'s/iter':>7s} {'peak GB':>8s} {'h for 100 ep':>12s}")
for m in ["nnunet2d", "ann_twin", "snn_lif_t4", "snn_lif_t8"]:
    r = json.load(open(os.path.join(fold_dir(c, m), "train_stats.json")))[-1]  # 2nd epoch: warm
    k = r.get("batch_divisor", 1)
    s_it = r["seconds"] / (r["iters"] + 0.5 * r["val_iters"])
    hours = s_it * k * (250 + 0.5 * 50) * 100 / 3600  # pilot iters were already x k
    print(f"{m:14s} {r['batch_size']:5d} {s_it:7.3f} {r.get('peak_mem_gb', float('nan')):8.1f} {hours:12.1f}")
print("\nT=1/T=2 cost about T/4 of the T=4 time; IF/PLIF about the same as LIF. Robustness: a few hours.")
print("T=8 trains with half the batch and twice the iterations (BATCH_DIVISOR=2) to fit in 80 GB.")
EOF
}

case "${1:-}" in
  pilot) pilot ;;
  main|control|ablation) train_group "$1" ;;
  report) report ;;
  robustness) python scripts/robustness.py --force; python scripts/analyze.py ;;
  all) train_group main; train_group control; report; train_group ablation
       python scripts/robustness.py; report ;;
  *) sed -n '2,11p' "$0"; exit 1 ;;
esac
