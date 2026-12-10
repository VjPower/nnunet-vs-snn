# nnU-Net vs SNN: what do spikes cost in brain tumour segmentation?

CS 525 course project: a 2D spiking U-Net vs nnU-Net 2D on MSD Task01 (BraTS), measured against
last semester's 3D nnU-Net (0.732 mean Dice) and SwinUNETR (0.811). It covers Idea 1 (the
accuracy cost and energy saving of spiking) and the Phase 4 ablations (timesteps, neuron type).
Idea 2 (robustness to noisy and incomplete MRI) is implemented but switched off
(`robustness.enabled: false` in `configs/experiment.yaml`); run it on demand with
`bash scripts/run_all.sh robustness`.

**Full write-up: [REPORT.md](REPORT.md).** To run it on a rented GPU, follow
[RUN_ON_GPU_POD.md](RUN_ON_GPU_POD.md).

## Results

From one full run on an H100 80 GB. All models were trained for 100 epochs on the same
387 / 97 patient split and scored per patient in 3D on the 97 validation patients. Energy is
an estimate from operation counts (4.6 pJ per MAC, 0.9 pJ per spike-driven add), not a
hardware measurement.

| Model | Dice WT | Dice TC | Dice ET | **Dice mean** | Gap to nnU-Net (p) | Est. energy / patient | vs nnU-Net |
|---|---|---|---|---|---|---|---|
| nnU-Net 2D | 0.899 | 0.828 | 0.749 | **0.825** | | 4,179 mJ | 1x |
| ANN twin (no spikes) | 0.899 | 0.823 | 0.747 | **0.823** | | 4,179 mJ | 1x |
| Spiking U-Net, LIF, T=1 | 0.872 | 0.800 | 0.735 | **0.802** | 0.023 (p<0.001) | 33 mJ | 0.8% |
| Spiking U-Net, LIF, T=2 | 0.880 | 0.807 | 0.744 | **0.810** | 0.015 (p=0.11) | 48 mJ | 1.1% |
| **Spiking U-Net, LIF, T=4 (main)** | 0.891 | 0.811 | 0.741 | **0.814** | 0.011 (p=0.24) | **79 mJ** | **1.9%** |
| Spiking U-Net, LIF, T=8 | 0.898 | 0.828 | 0.750 | **0.825** | 0.000 (p=0.65) | 193 mJ | 4.6% |
| Spiking U-Net, IF, T=4 | 0.897 | 0.828 | 0.751 | **0.826** | 0.000 (p=0.66) | 378 mJ | 9.1% |
| Spiking U-Net, PLIF, T=4 | 0.892 | 0.819 | 0.746 | **0.819** | 0.006 (p=0.90) | 107 mJ | 2.6% |

WT / TC / ET = whole tumour, tumour core, enhancing tumour. Gap = nnU-Net 2D minus the model's
mean Dice; p = paired Wilcoxon signed-rank test over the 97 patients.

![Accuracy vs estimated energy](results/figures/ablation_tradeoff.png)

- **Spiking costs about 1 Dice point**, and that gap is not statistically significant for the
  main model. The only significant loss is on the whole tumour (under 1 point).
- **The ANN twin matches nnU-Net**, so the gap comes from the spikes themselves, not from our
  other changes to the network.
- **More timesteps or no leak close the gap**: LIF at T = 8 and IF at T = 4 both match nnU-Net 2D.
- **Every spiking model needs under 10% of nnU-Net's estimated energy.** The main model fires
  only 2.6% of the time and needs about 50x less. More timesteps and less leak mean more
  spikes, so accuracy and energy trade off.
- **On the H100 itself, spiking is slower**: about 2x at inference, 2-11x per training epoch,
  and up to 10x the training memory. The saving needs event-driven (neuromorphic) hardware.
- **Enhancing tumour is the least affected region**; whole tumour is the most affected.

Tables, figures and per-patient scores are in [`results/`](results/); the auto-generated
report is [`results/report.md`](results/report.md).

## The models

| key | what it is | why it is there |
|---|---|---|
| `nnunet2d` | nnU-Net v2, 2D configuration, its own planned network | the real baseline |
| `snn_lif_t4` | spiking U-Net, LIF neurons, T = 4 timesteps | the main spiking model |
| `ann_twin` | the same U-Net with LeakyReLU instead of spikes | isolates the effect of spiking alone |
| `snn_lif_t1/t2/t8` | timestep ablation | Phase 4 |
| `snn_if_t4`, `snn_plif_t4` | neuron-type ablation (IF, parametric LIF) | Phase 4 |

All of them are **nnU-Net trainers**, so they share nnU-Net's whole pipeline: the same
preprocessing, patch sampling, augmentation, Dice + CE loss with deep supervision, SGD with poly
learning-rate decay, the same patient split and the same 100 epochs (x 250 iterations). Only the
network differs. That is how the "matched comparison" from the deck is enforced in code.

### How the spiking U-Net mirrors nnU-Net 2D

`snnseg/spiking_unet.py` reads nnU-Net's 2D plan and copies its depth, channels per stage, kernel
sizes, strides and convolutions per stage. Changes, each needed for spiking:

- **BatchNorm instead of InstanceNorm.** BN folds into the conv weights at inference, so the
  deployed SNN stays spike-driven; InstanceNorm needs per-image statistics at run time.
- **BN + neuron after each upsampling (transposed) conv,** so decoder convs receive spikes.
- **Direct input encoding:** each 2D slice (4 channels) is shown for T steps. The first conv sees
  the same image every step, so it is computed once. The output is the mean over T of a
  non-spiking 1x1 readout.
- LIF: tau = 2, threshold 1, hard reset, ATan surrogate gradient, trained with BPTT (SpikingJelly 2.1).

The ANN twin has exactly the same changes, so:

- `ann_twin` vs `snn_lif_t4` is the clean **cost of spiking**;
- `nnunet2d` vs `snn_lif_t4` is the comparison against the **unmodified** baseline;
- `ann_twin` vs `nnunet2d` shows what the BN/upsampling changes alone did.

## What gets measured (and where in the code)

| measurement | how | code |
|---|---|---|
| Dice, HD95 for WT / TC / ET | per patient on the restacked 3D volume, BraTS empty-region rules | `snnseg/metrics.py`, `scripts/evaluate.py` |
| significance | paired Wilcoxon signed-rank over the 97 validation patients | `scripts/analyze.py` |
| MACs, SOPs, firing rate | forward hooks during real sliding-window inference; SOPs counted exactly from the spike maps | `snnseg/opcount.py`, `scripts/cost.py` |
| estimated energy | 4.6 pJ / MAC, 0.9 pJ / SOP (Horowitz 2014, 45 nm); BN folded, membrane updates not counted | same |
| parameters, training time and peak memory, inference latency | logged by the trainer each epoch, timed at inference | `nnunet_trainers/snn_trainers.py`, `scripts/cost.py` |
| robustness (Idea 2, off by default) | Rician noise, bias field, Gibbs ringing (5 severities each), each sequence missing; relative robustness = corrupted / clean Dice | `snnseg/corruptions.py`, `scripts/robustness.py` |

The four questions from the deck map to sections of `results/report.md`:
Q1 cost of spiking (with p-values), Q2 gap decomposition 3D → 2D → spiking, Q3 operations and
energy, Q4 per-region Dice; then the ablation table. The Idea 2 robustness table and plots are
added only if the robustness stage has been run.

## Decisions to know about

- **Split.** No split from last semester was available, so this uses a new fixed patient split:
  387 train / 97 validation (seed 2026 in `configs/experiment.yaml`). The 3D numbers therefore come
  from a different split as well as a different pipeline; the report labels them as reference
  points.
- **Checkpoint.** Every model is scored with its final checkpoint, not the "best" one, because
  nnU-Net picks "best" on the validation patients.
- **Labels.** Training uses MSD's labels (edema, non-enhancing, enhancing), nnU-Net's default;
  WT/TC/ET are formed from the predicted labels at evaluation.
- **Optimiser.** The SNN uses nnU-Net's SGD (lr 0.01, momentum 0.99) so it is matched. On a toy
  task it learned under SGD, but more slowly than the ANN twin. If its pseudo-Dice is still near 0
  after about 10 epochs, use the fallback trainer `nnUNetTrainerSNN_LIF_T4_AdamW` and report it as
  a deviation.
- **Batch size.** Every model uses nnU-Net's planned 2D batch (105 slices of 192x160), except
  the T=8 spiking net, which needs ~92 GB at that batch. It trains with batch 53 and 500
  iterations per epoch (`BATCH_DIVISOR = 2` in the trainer), so it still sees the same number of
  slices in 100 epochs. Measured on an H100 80GB: nnU-Net 2D 4.8 GB, ANN twin 5.6 GB, SNN T=4 46 GB,
  SNN T=8 (half batch) 43 GB.
- **Corruptions** are applied to raw intensities inside the brain mask, before nnU-Net's
  normalisation, with a fixed seed per (patient, corruption, severity), so every model sees
  identical inputs. I implemented them in numpy instead of calling MONAI's transforms, but with
  the same definitions; severities are set in `configs/experiment.yaml`.
- **Energy is an estimate** of what neuromorphic hardware would spend. On the GPU the SNN is
  slower and uses more memory; the report says so next to the numbers.

## Layout

```
docs/                        the project proposal deck (CS 525)
configs/experiment.yaml      models, split, 3D reference numbers, energy constants, corruption severities
snnseg/                      spiking U-Net, metrics, op counter, corruptions, shared helpers
nnunet_trainers/             the nnU-Net trainers (found through $nnUNet_extTrainer)
scripts/
  setup_pod.sh               install + sanity checks
  prepare_data.sh            download MSD Task01, convert, plan/preprocess 2D, write split
  run_all.sh                 pilot | main | control | report | ablation | robustness (optional) | all
  train.sh MODEL             train one model (resumes automatically)
  evaluate.py / cost.py / robustness.py / analyze.py
tests/test_units.py          fast unit tests (metrics, corruptions, network, op counting)
tests/smoke_cpu.sh           end-to-end run on a tiny synthetic dataset (CPU, ~10 min)
```

Before shipping, this was run locally on CPU: the unit tests, and the full smoke pipeline (nnU-Net
plan/preprocess → train all trainer types → final validation → evaluate → cost → robustness →
report) on synthetic data. It was then run end to end on the real dataset on an H100 80 GB
(results above).
