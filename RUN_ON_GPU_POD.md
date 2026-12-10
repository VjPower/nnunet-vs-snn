# Running on a rented A100 80GB pod

Works on any Linux pod with an NVIDIA GPU and a PyTorch image (RunPod, Lambda, Vast, ...).
Examples use RunPod paths (`/workspace` is the persistent volume); elsewhere, set `WORK` to your
persistent disk.

## 1. Pick the pod

- **GPU:** A100 80GB. Training a T=8 SNN is the most memory-hungry step; the pilot (step 4) prints peak memory.
- **CPU:** 16 vCPUs or more. nnU-Net 2D training is often limited by CPU data augmentation, not
  the GPU. If `nvidia-smi` shows the GPU mostly idle, you need more CPUs (or raise `nnUNet_n_proc_DA`).
- **Disk:** 100 GB persistent volume (download 7.6 GB + extracted + converted + preprocessed + checkpoints).
- **Image:** PyTorch 2.6 or newer with CUDA 12 (e.g. RunPod "PyTorch 2.8"). Avoid torch 2.9.x:
  nnU-Net 2.8 does not support it.

## 2. Get the code onto the pod

From your laptop (or push the folder to a private GitHub repo and `git clone` it). On the pod the
folder is called `nnunet-vs-snn`, without spaces, which is safer for shell tools:

```bash
rsync -av --exclude results --exclude .git --exclude docs -e "ssh -p <port>" \
  ~/Downloads/"nnUnet vs SNN"/ root@<pod-ip>:/workspace/nnunet-vs-snn/
```

Then, on the pod:

```bash
cd /workspace/nnunet-vs-snn && bash scripts/setup_pod.sh
```

Setup checks the GPU and torch version, installs nnU-Net 2.8.1 + SpikingJelly 2.1.0, confirms
nnU-Net can find the trainers and runs the unit tests.

## 3. Data (about 30-40 min, mostly download and preprocessing)

```bash
tmux new -s snn
bash scripts/prepare_data.sh
```

It downloads MSD Task01 from MONAI's mirror of the official release, converts it to nnU-Net format,
runs `nnUNetv2_plan_and_preprocess -c 2d` and writes the 387/97 patient split. At the end it prints
the 2D plan (patch size, batch size, stages); keep that line for the report.

## 4. Pilot (about 15 min). Do this before the long runs

```bash
bash scripts/run_all.sh pilot
```

Trains nnU-Net 2D, the ANN twin and the SNN at T=4 and T=8 for 2 short epochs each (in a separate
folder that is then ignored), and prints seconds per iteration, peak GPU memory and projected hours
for 100 epochs. Use it to budget the rental. If a spiking model runs out of memory, set
`export SNNSEG_BATCH_SIZE=<smaller>` for that model only, and say so in the report.

## 5. The study

Each stage resumes where it stopped (checkpoints every 5 epochs), so after a disconnect
reattach with `tmux attach -t snn` or just run the same command again.

```bash
bash scripts/run_all.sh main        # nnU-Net 2D + spiking U-Net (Idea 1)
bash scripts/run_all.sh control     # ANN twin
bash scripts/run_all.sh report      # -> results/report.md (Q1-Q4 already answerable)
bash scripts/run_all.sh ablation    # T = 1, 2, 8; IF and PLIF neurons (Phase 4)
```

or all of it unattended: `bash scripts/run_all.sh all` (main, control, report, ablation, report).

Idea 2 (robustness) is switched off (`robustness.enabled: false` in `configs/experiment.yaml`),
so `all` skips it. To run it anyway on the trained models, add about 3-6 h:

```bash
bash scripts/run_all.sh robustness  # Idea 2, optional; also rewrites the report
```

Rough budget (guesses, not measured; the pilot gives the real numbers for your pod):

| stage | what | guess on A100 |
|---|---|---|
| main | nnU-Net 2D (~1-2 h) + SNN T=4 (~5-10 h) | 6-12 h |
| control | ANN twin | 1-2 h |
| ablation | T=1, T=2, T=8, IF, PLIF | 25-40 h |
| robustness (optional, off) | 97 patients x 20 conditions x 5 models | 3-6 h |

If the budget is tight, run `main`, `control` and `report` first: that answers Idea 1. Then add
`snn_lif_t2` and `snn_lif_t8` (`bash scripts/train.sh snn_lif_t2`, ...) before IF/PLIF.

While a model trains, check it with:

```bash
tail -f $WORK/logs/snn_lif_t4.log
```

nnU-Net also writes `progress.png` (loss and pseudo-Dice curves) in each model's `fold_0`
folder. **Check the SNN after about 10 epochs:** if its pseudo-Dice is still near 0, stop it and
train `nnUNetTrainerSNN_LIF_T4_AdamW` instead (change the `trainer:` of `snn_lif_t4` in
`configs/experiment.yaml`).

## 6. Bring the results home

```bash
rsync -av -e "ssh -p <port>" root@<pod-ip>:/workspace/nnunet-vs-snn/results ~/Downloads/"nnUnet vs SNN"/
```

`results/` holds `report.md`, `tables/*.csv`, `figures/*.png`, per-patient metrics (and the
robustness rows, if you ran Idea 2). Checkpoints are in `$WORK/nnUNet_results` (about 100 MB per model). Copy them too
if you might rerun evaluation later; then stop the pod.

## Troubleshooting

- **`Could not find requested nnunet trainer`**: run `source scripts/env.sh` in that shell (it
  sets `nnUNet_extTrainer`).
- **GPU idle and slow epochs**: CPU-bound augmentation. Use more vCPUs or `export nnUNet_n_proc_DA=24`.
- **Out of memory on a spiking model**: `export SNNSEG_BATCH_SIZE=...`, then `bash scripts/train.sh <model>`.
- **Final validation crashed after training finished**: `bash scripts/train.sh <model>` reruns only the validation.
- **Pipeline check without the real data** (CPU is fine): `WORK=/tmp/smoke bash tests/smoke_cpu.sh`.
