#!/usr/bin/env bash
# Train one model from configs/experiment.yaml, e.g.  scripts/train.sh snn_lif_t4
# Safe to re-run: resumes from the last checkpoint (every 5 epochs), skips finished models,
# and re-runs only the final validation if that is what is missing.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/env.sh
MODEL="$1"

read -r TRAINER DS CONF FOLD PLANS OUT NVAL < <(python - "$MODEL" <<'EOF'
import sys
from snnseg.common import fold_dir, load_config, val_cases
c = load_config(); m = sys.argv[1]
if m not in c["models"]:
    sys.exit(f"unknown model {m!r}; choose from {list(c['models'])}")
print(c["models"][m]["trainer"], c["dataset_id"], c["configuration"], c["fold"], c["plans"], fold_dir(c, m), len(val_cases(c)))
EOF
)
LOG="$WORK/logs/${MODEL}.log"
mkdir -p "$WORK/logs"

if [ -f "$OUT/checkpoint_final.pth" ]; then
  N_VAL=$(ls "$OUT/validation" 2>/dev/null | grep -c '\.nii\.gz$' || true)
  if [ "${SNNSEG_SKIP_FINAL_VAL:-0}" != "1" ] && [ "${N_VAL:-0}" -lt "$NVAL" ]; then
    echo "[$MODEL] trained; running final validation only"
    nnUNetv2_train "$DS" "$CONF" "$FOLD" -tr "$TRAINER" -p "$PLANS" ${SNNSEG_DEVICE:+-device "$SNNSEG_DEVICE"} --val 2>&1 | tee -a "$LOG"
  else
    echo "[$MODEL] already trained: $OUT"
  fi
  exit 0
fi
echo "[$MODEL] training $TRAINER -> $OUT  (log: $LOG)"
nnUNetv2_train "$DS" "$CONF" "$FOLD" -tr "$TRAINER" -p "$PLANS" ${SNNSEG_DEVICE:+-device "$SNNSEG_DEVICE"} --c 2>&1 | tee -a "$LOG"
