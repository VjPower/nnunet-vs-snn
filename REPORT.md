# What do spikes cost in brain tumour segmentation?

**A 2D spiking U-Net vs nnU-Net on MSD Task01 (BraTS)**

CS 525 Brain-Inspired Computing, course project. Team: Viraj Aurora, Jeel Patel, Vraj Shah, Harsh Gharlute.

All numbers below come from one complete run of this repository on a single H100 80 GB
(December 2026). The generated tables and per-patient scores are in [`results/`](results/);
[`results/report.md`](results/report.md) is the raw, auto-generated version of this report.

## Summary

- **Spiking costs very little accuracy.** The main spiking U-Net (LIF neurons, T = 4 timesteps)
  reaches a mean Dice of **0.814** against **0.825** for nnU-Net 2D. That 1.1-point gap is not
  statistically significant over the 97 validation patients (Wilcoxon p = 0.24). The only
  significant loss is on the whole tumour (-0.008, p = 0.0002).
- **The gap closes with more timesteps or a different neuron.** With T = 8, or with
  non-leaky IF neurons at T = 4, the spiking U-Net matches nnU-Net 2D (0.825 and 0.826).
- **The estimated energy saving is large.** Every spiking model needs under 10% of nnU-Net's
  estimated inference energy: from 0.8% (T = 1) to 9.1% (IF). The main model needs 1.9%
  (79 mJ against 4,179 mJ per patient).
- **Accuracy and energy trade off against each other.** More timesteps and less leak both
  mean more spikes. LIF at T = 8 gets the same accuracy as IF at T = 4 for half the energy.
- **On a GPU the spiking network is more expensive.** It is about 2x slower at inference and
  needs up to 10x more training memory. The saving only applies on event-driven
  (neuromorphic) hardware.

![Accuracy vs estimated energy](results/figures/ablation_tradeoff.png)

## 1. Question and setup

Last semester we segmented brain tumours in 3D (nnU-Net: 0.732 mean Dice; SwinUNETR: 0.811).
This project asks what it costs, in accuracy, to replace a conventional 2D network with a
**spiking** one, and what it might save in energy. The proposal posed four questions:

1. How much Dice does spiking cost, compared with the same 2D network without spikes?
2. How much of the gap to our 3D results comes from going 2D, and how much from spiking?
3. How much computation and estimated energy does the spiking network save?
4. Which tumour region suffers most?

Phase 4 then varies the number of timesteps (T = 1, 2, 4, 8) and the neuron model
(LIF, IF, PLIF). Idea 2 (robustness to corrupted MRI) is implemented in this repository
but was **not run**: the team dropped it from the study.

### Data

- **Dataset:** MSD Task01 Brain Tumour, 484 labelled patients with 4 MRI sequences each
  (FLAIR, T1, T1-Gd, T2).
- **Split:** a new fixed patient-level split (seed 2026), 387 training and 97 validation
  patients. Every model uses the same split.
- **Preprocessing:** nnU-Net's own, using its 2D configuration (192 x 160 patches,
  batch size 105).

### Models

All eight models have the same U-Net layout: 6 stages, 32 to 512 channels, 2 convolutions
per stage, and 20.6 M parameters. That layout is the one nnU-Net plans for this dataset.

| Model | What it is | Why it is there |
|---|---|---|
| nnU-Net 2D | nnU-Net v2 trainer, unchanged | the strong conventional baseline |
| Spiking U-Net (LIF, T=4) | the same layout with leaky integrate-and-fire neurons, 4 timesteps | the main spiking model |
| ANN twin | the spiking U-Net's exact code, with LeakyReLU instead of spikes and T = 1 | separates the effect of spikes from our other design changes (BatchNorm instead of InstanceNorm, BN after upsampling) |
| LIF, T = 1 / 2 / 8 | the main model with fewer or more timesteps | Phase 4: timesteps |
| IF, T = 4 / PLIF, T = 4 | no leak / a learnable leak per layer | Phase 4: neuron type |

The spiking models are trained **directly**, with surrogate gradients (SpikingJelly, ATan
surrogate). They are not converted from a trained conventional network. Each image enters
the network directly: the first convolution is computed once and repeated over the T
timesteps. The output is the average of the final 1 x 1 convolution over the timesteps.

### Training (identical for every model)

- **Schedule:** 100 epochs of 250 iterations each.
- **Optimiser:** SGD with nnU-Net's settings (learning rate 0.01, polynomial decay,
  Nesterov momentum 0.99).
- **Loss:** Dice + cross-entropy with deep supervision.
- **Other settings:** nnU-Net's data augmentation, and no `torch.compile`.
- **The one exception:** T = 8 does not fit in 80 GB at batch 105. It trains at batch 53
  with twice as many iterations, so it sees the same number of slices.

### Measurement

- **Accuracy:** Dice and HD95 for whole tumour (WT), tumour core (TC) and enhancing tumour
  (ET). They are computed per patient on the restacked 3D volume and averaged over the
  97 patients.
- **Empty regions:** we follow the BraTS rules. If prediction and label are both empty, the
  patient scores Dice 1 and HD95 0. If only one is empty, the patient scores Dice 0 and an
  HD95 of 373 mm.
- **Significance:** paired two-sided Wilcoxon signed-rank tests over patients.
- **Energy:** E = 4.6 pJ x MAC + 0.9 pJ x SOP, using the 45 nm numbers from Horowitz (2014).
  - Multiply-accumulates (MACs) are counted for real-valued inputs.
  - Synaptic operations (SOPs) are counted exactly from the binary spike maps, during real
    sliding-window inference on 20 validation patients.
  - BatchNorm is folded into the convolutions, and membrane-potential updates are not counted.

## 2. Results

### Accuracy (97 validation patients)

| Model | Dice WT | Dice TC | Dice ET | **Dice mean** | HD95 WT (mm) | HD95 TC (mm) | HD95 ET, median (mm) |
|---|---|---|---|---|---|---|---|
| nnU-Net 2D | 0.899 | 0.828 | 0.749 | **0.825** | 7.9 | 8.4 | 2.83 |
| ANN twin (no spikes) | 0.899 | 0.823 | 0.747 | **0.823** | 8.4 | 8.2 | 3.00 |
| Spiking U-Net (LIF, T=4) | 0.891 | 0.811 | 0.741 | **0.814** | 10.2 | 8.2 | 2.45 |
| Spiking U-Net (LIF, T=1) | 0.872 | 0.800 | 0.735 | **0.802** | 12.9 | 8.4 | 2.45 |
| Spiking U-Net (LIF, T=2) | 0.880 | 0.807 | 0.744 | **0.810** | 10.7 | 8.6 | 2.45 |
| Spiking U-Net (LIF, T=8) | 0.898 | 0.828 | 0.750 | **0.825** | 8.1 | 7.8 | 2.24 |
| Spiking U-Net (IF, T=4) | 0.897 | 0.828 | 0.751 | **0.826** | 7.8 | 7.8 | 2.24 |
| Spiking U-Net (PLIF, T=4) | 0.892 | 0.819 | 0.746 | **0.819** | 11.0 | 7.4 | 2.24 |

HD95 for WT and TC is the mean over patients. For ET we report the **median**: 6 or 7
patients per model have no enhancing tumour in either the prediction or the label, so they
get the fixed 373 mm penalty. That lifts every model's ET mean to about 27-31 mm and hides
the real boundary error of 2-3 mm. The penalty count is nearly the same for every model,
so comparisons between models are unaffected.

### Q1: How much Dice does spiking cost?

Main spiking model (LIF, T=4) against each conventional network. The gap is the
conventional network minus the spiking one, so a positive gap means spiking loses Dice.

| Region | vs nnU-Net 2D: gap | p | vs ANN twin: gap | p |
|---|---|---|---|---|
| WT | 0.008 | **0.0002** | 0.008 | **0.0003** |
| TC | 0.017 | 0.40 | 0.012 | 0.67 |
| ET | 0.008 | 0.87 | 0.006 | 0.97 |
| mean | 0.011 | 0.24 | 0.009 | 0.53 |

**Answer:** about 1 Dice point on average, and that is within patient-to-patient noise.
The only significant loss is on the whole tumour, and it is small (under 1 point). The ANN
twin scores within 0.2 points of nnU-Net 2D. So our architecture changes (BatchNorm, the
extra normalisation after upsampling) cost almost nothing, and nearly the whole gap comes
from the spikes themselves.

### Q2: How much of the gap to 3D comes from going 2D, and how much from spiking?

| | 3D nnU-Net (last semester) | 2D nnU-Net | 2D spiking (LIF, T=4) |
|---|---|---|---|
| Mean Dice | 0.732 | 0.825 | 0.814 |
| ET Dice | 0.584 | 0.749 | 0.741 |

![From 3D to 2D to spiking](results/figures/q2_gap.png)

**Answer:** the cost of spiking is clear: 0.011 mean Dice. The cost of going 2D cannot be
measured from these numbers. Our 2D nnU-Net scores *higher* than last semester's 3D
nnU-Net, which is the opposite of what is usually expected. Last semester's run used a
different pipeline, split and machine, so the most likely cause is a difference in setup,
not a real advantage for 2D. Answering Q2 properly would need a 3D nnU-Net trained with
this repository's split and 100-epoch budget.

### Q3: How much computation and energy does spiking save?

| Model | GMAC / volume | GSOP / volume | Firing rate | Energy (mJ / volume) | vs nnU-Net | Inference (s / volume, H100) | Training (s / epoch) | Training peak memory (GB) |
|---|---|---|---|---|---|---|---|---|
| nnU-Net 2D | 908.5 | 0 | | 4,179 | 1x | 1.18 | 14.8 | 4.8 |
| ANN twin | 908.5 | 0 | | 4,179 | 1x | 1.11 | 24.2 | 5.6 |
| LIF, T=1 | 4.8 | 12.3 | 1.4% | 33 | 0.008x | 2.05 | 26.9 | 16.6 |
| LIF, T=2 | 4.8 | 28.3 | 2.0% | 48 | 0.011x | 2.07 | 44.9 | 26.3 |
| **LIF, T=4** | 4.8 | 62.9 | 2.6% | **79** | **0.019x** | 2.10 | 81.5 | 46.0 |
| LIF, T=8 | 4.8 | 189.9 | 4.4% | 193 | 0.046x | 2.14 | 158.6 | 43.4 (batch 53) |
| IF, T=4 | 4.8 | 395.8 | 14.3% | 378 | 0.091x | 2.07 | 81.7 | 46.0 |
| PLIF, T=4 | 4.8 | 93.9 | 4.3% | 107 | 0.026x | 2.09 | 83.8 | 46.2 |

![Estimated energy](results/figures/q3_energy.png)

**Answer:** in this model, the main spiking network needs about 50x less energy than
nnU-Net 2D (1.9%).

- **Why it saves so much:** only 2.6% of its neurons fire at each timestep. Each spike
  triggers an addition (0.9 pJ) instead of a multiply-add (4.6 pJ).
- **What multiply-adds remain:** only the 4.8 GMAC of the first convolution, which sees the
  real-valued MRI. It runs once, not at every timestep, so it is the same for every T. The
  final readout reads spikes, so it counts as additions.
- **Where the firing happens:** the highest-resolution layers fire most, at about 4-6% in
  the first encoder layer and the last decoder layers. The deep, low-resolution layers fire at
  about 1%.

![Firing rate per layer](results/figures/q3_firing_per_layer.png)

These are **estimates**, and the caveats matter:

- the energy model ignores memory access and membrane-potential updates;
- the 45 nm per-operation figures are generic, not those of a specific neuromorphic chip;
- on the H100 we actually used, the spiking models were about **2x slower** at inference,
  **2-11x slower** to train per epoch, and needed **3-10x more training memory**. Training
  through time has to store every timestep's activations.

### Q4: Which tumour region suffers most?

![Dice by region](results/figures/q4_regions.png)

**Answer:** spiking costs most on the **whole tumour**, the only region where the loss is
significant for most spiking models. It costs least on the **enhancing tumour**, which
was hardest in 3D. There, every spiking model scores 0.735-0.751, against nnU-Net's 0.749,
and none of the differences is significant. Enhancing tumour stays the hardest region in
absolute terms for every model.

### Phase 4: timesteps and neuron type

Every spiking model is tested against nnU-Net 2D. The gap is nnU-Net minus the spiking
model, and the p-values come from paired Wilcoxon tests over patients.

| Neuron | T | Dice mean | Gap to nnU-Net | p (mean) | p (WT) | Energy (mJ) | Firing rate |
|---|---|---|---|---|---|---|---|
| LIF | 1 | 0.802 | +0.023 | **0.0007** | **<0.001** | 33 | 1.4% |
| LIF | 2 | 0.810 | +0.015 | 0.11 | **<0.001** | 48 | 2.0% |
| LIF | 4 | 0.814 | +0.011 | 0.24 | **0.0002** | 79 | 2.6% |
| LIF | 8 | 0.825 | 0.000 | 0.65 | 0.055 | 193 | 4.4% |
| IF | 4 | 0.826 | -0.000 | 0.66 | **0.038** | 378 | 14.3% |
| PLIF | 4 | 0.819 | +0.006 | 0.90 | **0.0009** | 107 | 4.3% |

![Dice vs timesteps](results/figures/ablation_timesteps.png)

(The y-axis of this chart starts at 0.80, which exaggerates the slope. The whole range is
2.3 Dice points.)

- **Timesteps:** Dice rises with every doubling of T: 0.802, 0.810, 0.814, 0.825. Only
  T = 1 is significantly worse than nnU-Net on mean Dice, and only T = 8 removes the
  whole-tumour gap. The firing rate rises with T, so energy grows faster than T: it is
  6x higher from T = 1 to T = 8.
- **Neuron type:** removing the leak (IF) gives the best accuracy at T = 4, matching
  nnU-Net. But the neurons then fire 5.6x more often than LIF, which costs 4.8x the energy.
  A learnable leak (PLIF) falls in between on both accuracy and energy.
- **Best trade-off:** LIF at T = 8 matches nnU-Net's mean Dice at 4.6% of its estimated
  energy, half the energy of IF at T = 4. If a 1-point loss that isn't statistically
  significant is acceptable, LIF at T = 4 gets there for 1.9%.

## 3. Limitations

- **One split, one seed, one fold.** The differences between spiking models are 0.5-2
  Dice points. A second seed or fold would show how much of that ordering is stable.
- **100 epochs**, not nnU-Net's default 1,000, for every model, so the comparison is fair.
  Absolute scores, including nnU-Net's, would probably rise with longer training.
- **2D only.** Q2 needs a 3D nnU-Net trained in this same pipeline to be answered properly.
- **Energy is estimated, not measured.** No neuromorphic hardware was used. Memory traffic
  and membrane updates are not counted.
- **Idea 2 (robustness) was not run.** The code is still here
  (`snnseg/corruptions.py`, `scripts/robustness.py`); see the README to run it.
- **No checkpoints are stored in this repository**: the trained weights were not kept
  after the run. Everything here can be reproduced with the commands below.

## 4. Reproducing

```bash
bash scripts/setup_pod.sh
bash scripts/prepare_data.sh
bash scripts/run_all.sh all
```

See [RUN_ON_GPU_POD.md](RUN_ON_GPU_POD.md). On an H100, the full run (8 models plus
evaluation) took about 15.5 hours of wall-clock time:

| Model | Training time |
|---|---|
| nnU-Net 2D | 25 min |
| LIF, T = 4 | 2.3 h |
| ANN twin | 40 min |
| LIF, T = 1 | 45 min |
| LIF, T = 2 | 1.25 h |
| LIF, T = 8 | 4.4 h |
| IF, T = 4 | 2.3 h |
| PLIF, T = 4 | 2.3 h |

Validation and scoring took about 5-10 minutes per model.
