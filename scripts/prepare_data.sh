#!/usr/bin/env bash
# Download MSD Task01_BrainTumour (~7.6 GB), convert it for nnU-Net, plan + preprocess the 2D
# configuration, and write the fixed patient split.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/env.sh
NP="${NP:-$(( $(nproc) > 16 ? 16 : $(nproc) ))}"

DL="$WORK/download"
mkdir -p "$DL"
TAR="$DL/Task01_BrainTumour.tar"
URL="https://msd-for-monai.s3-us-west-2.amazonaws.com/Task01_BrainTumour.tar"   # MONAI's mirror of the MSD release

if [ ! -d "$nnUNet_raw/Dataset001_BrainTumour" ]; then
  if [ ! -d "$DL/Task01_BrainTumour" ]; then
    if [ ! -f "$TAR.done" ]; then
      # One HTTP stream from this US bucket can be very slow far from the US; aria2 opens 16.
      if command -v aria2c >/dev/null; then
        aria2c -x 16 -s 16 -k 1M -c --file-allocation=none --summary-interval=30 --console-log-level=warn \
          -d "$DL" -o "$(basename "$TAR")" "$URL"
      else
        wget -c -q --show-progress -O "$TAR" "$URL"
      fi
      touch "$TAR.done"
    fi
    echo "md5 (MONAI lists 240a19d752f0d9e9101544901065d872):"; md5sum "$TAR" || true
    tar -xf "$TAR" -C "$DL"
  fi
  # MSD -> nnU-Net format: imagesTr/BRATS_xxx_000{0..3}.nii.gz (FLAIR, T1, T1Gd, T2), labelsTr/BRATS_xxx.nii.gz
  nnUNetv2_convert_MSD_dataset -i "$DL/Task01_BrainTumour" -np "$NP"
fi
echo "Labelled cases: $(ls "$nnUNet_raw/Dataset001_BrainTumour/labelsTr" | grep -c nii.gz)  (expect 484)"

if [ ! -f "$nnUNet_preprocessed/Dataset001_BrainTumour/nnUNetPlans.json" ] || \
   [ ! -d "$nnUNet_preprocessed/Dataset001_BrainTumour/nnUNetPlans_2d" ]; then
  nnUNetv2_plan_and_preprocess -d 1 -c 2d -np "$NP" --verify_dataset_integrity
fi
python scripts/make_split.py

python - <<'EOF'
import json, os
p = os.path.join(os.environ["nnUNet_preprocessed"], "Dataset001_BrainTumour", "nnUNetPlans.json")
c = json.load(open(p))["configurations"]["2d"]
k = c["architecture"]["arch_kwargs"]
print(f"2D plan: patch {c['patch_size']}, batch {c['batch_size']}, stages {k['n_stages']}, "
      f"features {k['features_per_stage']}")
EOF
echo "Data ready. Downloaded tar can be deleted: rm -rf $DL"
