# Source this in every shell on the pod:  source scripts/env.sh
# WORK is where data and checkpoints live. Put it on the pod's persistent volume
# (RunPod: /workspace; Lambda / Vast: your mounted disk), not on the container disk.
export REPO="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/.." && pwd)"  # works when sourced from bash or zsh
export WORK="${WORK:-/workspace/nnunet-vs-snn-work}"

# Pod images often keep PyTorch in a venv (Vast.ai: /venv/main). Activate it if nothing is active.
if [ -z "${VIRTUAL_ENV:-}" ] && [ -f /venv/main/bin/activate ]; then
  source /venv/main/bin/activate >/dev/null
fi

export nnUNet_raw="$WORK/nnUNet_raw"
export nnUNet_preprocessed="$WORK/nnUNet_preprocessed"
export nnUNet_results="${nnUNet_results:-$WORK/nnUNet_results}"
export nnUNet_extTrainer="$REPO/nnunet_trainers"   # where nnU-Net finds our trainers
export nnUNet_compile=f                            # same for every model (see snn_trainers.py)
export SNNSEG_RESULTS="${SNNSEG_RESULTS:-$REPO/results}"
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"

# CPU workers for nnU-Net's data augmentation. 2D training is often CPU-bound:
# rent a pod with >= 16 vCPUs, and raise this if the GPU sits idle.
export nnUNet_n_proc_DA="${nnUNet_n_proc_DA:-$(( $(nproc 2>/dev/null || echo 8) > 24 ? 24 : $(nproc 2>/dev/null || echo 8) ))}"

mkdir -p "$nnUNet_raw" "$nnUNet_preprocessed" "$nnUNet_results" "$SNNSEG_RESULTS"
