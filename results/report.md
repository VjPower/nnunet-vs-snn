# Results: 2D spiking U-Net vs nnU-Net on MSD Task01 (BraTS)

Validation: fold 0 of a fixed patient split (seed 2026). Dice/HD95 per patient in 3D, mean over patients. nnU-Net validation predictions use test-time mirroring.

## Accuracy

| model | Dice WT | Dice TC | Dice ET | Dice mean | HD95 WT (mm) | HD95 TC (mm) | HD95 ET (mm) | n |
|---|---|---|---|---|---|---|---|---|
| nnU-Net 2D | 0.899 | 0.828 | 0.749 | 0.825 | 7.90 | 8.38 | 30.99 | 97 |
| Spiking U-Net (LIF, T=4) | 0.891 | 0.811 | 0.741 | 0.814 | 10.20 | 8.23 | 28.66 | 97 |
| ANN twin (no spikes) | 0.899 | 0.823 | 0.747 | 0.823 | 8.40 | 8.24 | 27.49 | 97 |
| Spiking U-Net (LIF, T=1) | 0.872 | 0.800 | 0.735 | 0.802 | 12.87 | 8.41 | 31.42 | 97 |
| Spiking U-Net (LIF, T=2) | 0.880 | 0.807 | 0.744 | 0.810 | 10.70 | 8.59 | 28.39 | 97 |
| Spiking U-Net (LIF, T=8) | 0.898 | 0.828 | 0.750 | 0.825 | 8.09 | 7.75 | 30.85 | 97 |
| Spiking U-Net (IF, T=4) | 0.897 | 0.828 | 0.751 | 0.826 | 7.83 | 7.76 | 30.80 | 97 |
| Spiking U-Net (PLIF, T=4) | 0.892 | 0.819 | 0.746 | 0.819 | 10.99 | 7.44 | 31.16 | 97 |
| 3D nnU-Net (last sem.) |  |  | 0.584 | 0.732 |  |  |  |  |
| 3D SwinUNETR (last sem.) |  |  |  | 0.811 |  |  |  |  |

3D rows are last semester's runs (different pipeline): reference points, not a head-to-head.

## Q1: Dice cost of spiking (Spiking U-Net (LIF, T=4) vs nnU-Net 2D)

difference = non-spiking minus spiking (positive = spiking loses Dice). Paired two-sided Wilcoxon signed-rank test over patients.

| region | nnU-Net 2D | Spiking U-Net (LIF, T=4) | difference | Wilcoxon p | n |
|---|---|---|---|---|---|
| WT | 0.899 | 0.891 | 0.008 | 0.00023 | 97 |
| TC | 0.828 | 0.811 | 0.017 | 0.4 | 97 |
| ET | 0.749 | 0.741 | 0.008 | 0.87 | 97 |
| mean | 0.825 | 0.814 | 0.011 | 0.24 | 97 |

## Q1: Dice cost of spiking (Spiking U-Net (LIF, T=4) vs ANN twin (no spikes))

difference = non-spiking minus spiking (positive = spiking loses Dice). Paired two-sided Wilcoxon signed-rank test over patients.

| region | ANN twin (no spikes) | Spiking U-Net (LIF, T=4) | difference | Wilcoxon p | n |
|---|---|---|---|---|---|
| WT | 0.899 | 0.891 | 0.008 | 0.00027 | 97 |
| TC | 0.823 | 0.811 | 0.012 | 0.67 | 97 |
| ET | 0.747 | 0.741 | 0.006 | 0.97 | 97 |
| mean | 0.823 | 0.814 | 0.009 | 0.53 | 97 |

## Q2: Where does the gap to 3D come from?

| region | 3D nnU-Net | 2D nnU-Net | 2D SNN | cost of 2D (3D-2D) | cost of spiking (2D ANN-SNN) | total gap (3D-SNN) |
|---|---|---|---|---|---|---|
| mean | 0.732 | 0.825 | 0.814 | -0.093 | 0.011 | -0.082 |
| WT |  | 0.899 | 0.891 |  | 0.008 |  |
| TC |  | 0.828 | 0.811 |  | 0.017 |  |
| ET | 0.584 | 0.749 | 0.741 | -0.165 | 0.008 | -0.157 |

Caveat: the 3D numbers come from last semester's pipeline and split.

## Q3: Computation and estimated energy

Energy = 4.6 pJ x MAC + 0.9 pJ x SOP (Horowitz 2014, 45 nm). Measured during sliding-window inference on 20 validation patients, no mirroring. BN folded, membrane updates not counted. Latency and memory are GPU numbers: on a GPU the SNN does not save energy.

| model | params (M) | train s/epoch | train peak mem (GB) | train batch | patch latency (ms) | s / volume | GMAC / volume | GSOP / volume | energy (mJ / volume) | energy vs nnU-Net 2D | firing rate |
|---|---|---|---|---|---|---|---|---|---|---|---|
| nnU-Net 2D | 20.62 | 14.8 | 4.8 | 105 | 3.5 | 1.18 | 908.5 | 0.0 | 4179.2 | 1.000x |  |
| Spiking U-Net (LIF, T=4) | 20.62 | 81.5 | 46.0 | 105 | 6.9 | 2.10 | 4.8 | 62.9 | 78.7 | 0.019x | 0.0255 |
| ANN twin (no spikes) | 20.62 | 24.2 | 5.6 | 105 | 3.1 | 1.11 | 908.5 | 0.0 | 4179.2 | 1.000x |  |
| Spiking U-Net (LIF, T=1) | 20.62 | 26.9 | 16.6 | 105 | 6.8 | 2.05 | 4.8 | 12.3 | 33.2 | 0.008x | 0.0140 |
| Spiking U-Net (LIF, T=2) | 20.62 | 44.9 | 26.3 | 105 | 7.0 | 2.07 | 4.8 | 28.3 | 47.6 | 0.011x | 0.0195 |
| Spiking U-Net (LIF, T=8) | 20.62 | 158.6 | 43.4 | 53 | 7.0 | 2.14 | 4.8 | 189.9 | 193.0 | 0.046x | 0.0441 |
| Spiking U-Net (IF, T=4) | 20.62 | 81.7 | 46.0 | 105 | 6.9 | 2.07 | 4.8 | 395.8 | 378.3 | 0.091x | 0.1425 |
| Spiking U-Net (PLIF, T=4) | 20.62 | 83.8 | 46.2 | 105 | 7.2 | 2.09 | 4.8 | 93.9 | 106.6 | 0.026x | 0.0425 |

## Phase 4: timesteps and neuron type

gap = nnU-Net 2D minus the spiking model (positive = spiking loses Dice); p = paired two-sided Wilcoxon signed-rank test against nnU-Net 2D over patients.

| neuron | T | model | Dice mean | Dice WT | Dice TC | Dice ET | gap to nnU-Net 2D (mean) | p (mean) | p (WT) | energy (mJ / volume) | firing rate | train s/epoch |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| IF | 4 | Spiking U-Net (IF, T=4) | 0.826 | 0.897 | 0.828 | 0.751 | -0.000 | 0.66 | 0.038 | 378.3 | 0.1425 | 81.7 |
| LIF | 1 | Spiking U-Net (LIF, T=1) | 0.802 | 0.872 | 0.800 | 0.735 | 0.023 | 0.00065 | 1.5e-09 | 33.2 | 0.0140 | 26.9 |
| LIF | 2 | Spiking U-Net (LIF, T=2) | 0.810 | 0.880 | 0.807 | 0.744 | 0.015 | 0.11 | 1.1e-06 | 47.6 | 0.0195 | 44.9 |
| LIF | 4 | Spiking U-Net (LIF, T=4) | 0.814 | 0.891 | 0.811 | 0.741 | 0.011 | 0.24 | 0.00023 | 78.7 | 0.0255 | 81.5 |
| LIF | 8 | Spiking U-Net (LIF, T=8) | 0.825 | 0.898 | 0.828 | 0.750 | 0.000 | 0.65 | 0.055 | 193.0 | 0.0441 | 158.6 |
| PLIF | 4 | Spiking U-Net (PLIF, T=4) | 0.819 | 0.892 | 0.819 | 0.746 | 0.006 | 0.9 | 0.00087 | 106.6 | 0.0425 | 83.8 |

## Figures

![ablation_timesteps](figures/ablation_timesteps.png)
![ablation_tradeoff](figures/ablation_tradeoff.png)
![q2_gap](figures/q2_gap.png)
![q3_energy](figures/q3_energy.png)
![q3_firing_per_layer](figures/q3_firing_per_layer.png)
![q4_regions](figures/q4_regions.png)
