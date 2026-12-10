#!/usr/bin/env bash
# One-time setup on a fresh GPU pod (Ubuntu + CUDA + PyTorch image).
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/env.sh   # also activates the image's venv (e.g. /venv/main on Vast.ai)

python - <<'EOF'
import sys, torch
v = tuple(int(x) for x in torch.__version__.split("+")[0].split(".")[:2])
print(f"python {sys.version.split()[0]}  torch {torch.__version__}  cuda {torch.version.cuda}  "
      f"gpu {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NONE'}")
if not torch.cuda.is_available():
    sys.exit("No CUDA GPU visible. Pick a pod image with PyTorch + CUDA.")
if v < (2, 6):
    sys.exit("torch >= 2.6 needed (SpikingJelly 2.1). Pick a newer PyTorch image or: pip install -U torch")
if v[:2] == (2, 9):
    sys.exit("nnU-Net 2.8 excludes torch 2.9.x. Use a pod image with torch 2.6-2.8 or >= 2.10.")
EOF

# Pin the image's CUDA torch so no dependency can replace it with another build.
CONSTRAINTS="$(mktemp)"
python - > "$CONSTRAINTS" <<'EOF'
import importlib.metadata as m
for p in ("torch", "torchvision", "torchaudio", "triton"):
    try:
        print(f"{p}=={m.version(p)}")
    except m.PackageNotFoundError:
        pass
EOF
python -m pip install -q -c "$CONSTRAINTS" -r requirements.txt
# SpikingJelly declares torchaudio, tensorboard etc. as hard dependencies but the neuron code
# used here only needs torch, so install it without dependencies (plus the few it imports).
python -m pip install -q -c "$CONSTRAINTS" loguru packaging tqdm h5py
python -m pip install -q --no-deps spikingjelly==2.1.0
rm -f "$CONSTRAINTS"
command -v tmux >/dev/null && command -v aria2c >/dev/null || (apt-get update -qq && apt-get install -y -qq tmux aria2 >/dev/null) || true

python - <<'EOF'
import torch
from spikingjelly.activation_based import neuron, functional, surrogate  # noqa: F401
from nnunetv2.utilities.find_objects import recursive_find_trainer_class_by_name as f
for n in ["nnUNetTrainerBaseline", "nnUNetTrainerANNTwin", "nnUNetTrainerSNN_LIF_T4"]:
    print("found trainer", f(n).__name__)
print("torch still", torch.__version__, "cuda", torch.cuda.is_available())
EOF
python tests/test_units.py
echo "Setup OK. WORK=$WORK  (edit scripts/env.sh or export WORK=... to change)"
