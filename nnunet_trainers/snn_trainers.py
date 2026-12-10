"""nnU-Net trainers for this study.

nnU-Net finds these by class name through the `nnUNet_extTrainer` environment variable, which
scripts/env.sh points at this folder. Every model therefore goes through nnU-Net's own data
pipeline: the same preprocessing, patch sampling, augmentation, loss (Dice + CE with deep
supervision), optimiser (SGD, poly LR), patient split and number of epochs. Only the network differs.

Trainers
--------
nnUNetTrainerBaseline          nnU-Net 2D, unmodified network, `EPOCHS` epochs.
nnUNetTrainerANNTwin           Our U-Net with BN + LeakyReLU (no spikes). Isolates the effect of spiking.
nnUNetTrainerSNN_<N>_T<t>      Spiking U-Net, neuron N in {LIF, IF, PLIF}, t timesteps in {1, 2, 4, 8}.
nnUNetTrainerSNN_<N>_T<t>_AdamW  Same, AdamW instead of SGD. Fallback if SGD does not train the SNN well.

Environment overrides (for pilots and smoke tests only; never set them for the real runs):
SNNSEG_EPOCHS, SNNSEG_ITERS, SNNSEG_VAL_ITERS, SNNSEG_BATCH_SIZE, SNNSEG_SKIP_FINAL_VAL=1
"""
import json
import os
import time
from os.path import join

import torch

from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer
from nnunetv2.training.lr_scheduler.polylr import PolyLRScheduler

from snnseg.spiking_unet import build_from_nnunet_kwargs

EPOCHS = 100  # last semester's 3D runs also used 100 epochs


def _env_int(name):
    v = os.environ.get(name)
    return int(v) if v not in (None, "") else None


class _StudyMixin:
    """Shared schedule, logging of time and peak GPU memory, and pilot switches."""

    # nnU-Net introspects this exact signature to record its init kwargs, so no *args/**kwargs here.
    def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict,
                 device: torch.device = torch.device("cuda")):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.num_epochs = _env_int("SNNSEG_EPOCHS") or EPOCHS
        self.save_every = 5  # nnU-Net default is 50; rented pods get preempted, so checkpoint often
        if _env_int("SNNSEG_ITERS"):
            self.num_iterations_per_epoch = _env_int("SNNSEG_ITERS")
        if _env_int("SNNSEG_VAL_ITERS"):
            self.num_val_iterations_per_epoch = _env_int("SNNSEG_VAL_ITERS")
        self._study_stats = []

    def _do_i_compile(self):
        # torch.compile is off for every model so training times are comparable
        # (and it does not trace SpikingJelly's stateful neurons reliably).
        return False

    # Models too big for the planned batch (SNN T=8 on 80 GB) split it: batch / k with k x the
    # iterations per epoch, so they still see the same number of training slices in 100 epochs.
    BATCH_DIVISOR = 1

    def _set_batch_size_and_oversample(self):
        super()._set_batch_size_and_oversample()
        k = self.BATCH_DIVISOR
        if k > 1:
            old = self.batch_size
            self.batch_size = -(-old // k)
            self.num_iterations_per_epoch *= k
            self.num_val_iterations_per_epoch *= k
            self.print_to_log_file(f"BATCH_DIVISOR={k}: batch size {old} -> {self.batch_size}, "
                                   f"{self.num_iterations_per_epoch} iterations per epoch (same slices per epoch)")
        bs = _env_int("SNNSEG_BATCH_SIZE")
        if bs:
            self.print_to_log_file(f"SNNSEG_BATCH_SIZE override: batch size {self.batch_size} -> {bs}")
            self.batch_size = bs

    def on_epoch_start(self):
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)
        self._epoch_t0 = time.time()
        super().on_epoch_start()

    def on_epoch_end(self):
        rec = {"epoch": self.current_epoch, "seconds": time.time() - self._epoch_t0,
               "batch_size": self.batch_size, "iters": self.num_iterations_per_epoch,
               "val_iters": self.num_val_iterations_per_epoch, "batch_divisor": self.BATCH_DIVISOR}
        if self.device.type == "cuda":
            rec["peak_mem_gb"] = torch.cuda.max_memory_allocated(self.device) / 1024 ** 3
        self._study_stats.append(rec)
        if self.local_rank == 0:
            path = join(self.output_folder, "train_stats.json")
            old = []
            if os.path.isfile(path) and len(self._study_stats) == 1:
                with open(path) as f:
                    old = [r for r in json.load(f) if r["epoch"] < self.current_epoch]  # resumed run
                self._study_stats = old + self._study_stats
            with open(path, "w") as f:
                json.dump(self._study_stats, f, indent=1)
        if "peak_mem_gb" in rec:
            self.print_to_log_file(f"Peak GPU memory this epoch: {rec['peak_mem_gb']:.2f} GB")
        super().on_epoch_end()

    def perform_actual_validation(self, save_probabilities: bool = False):
        if os.environ.get("SNNSEG_SKIP_FINAL_VAL") == "1":
            self.print_to_log_file("SNNSEG_SKIP_FINAL_VAL=1: skipping final validation")
            return
        super().perform_actual_validation(save_probabilities)


class nnUNetTrainerBaseline(_StudyMixin, nnUNetTrainer):
    """nnU-Net 2D with its own planned network; only the schedule length differs from the default."""


class _UNet2DTrainer(_StudyMixin, nnUNetTrainer):
    SPIKING = True
    T = 4
    NEURON = "lif"
    TAU = 2.0
    V_THRESHOLD = 1.0
    OPTIMIZER = "sgd"

    @classmethod
    def build_network_architecture(cls, plans_manager, configuration_manager, num_input_channels,
                                   num_output_channels, enable_deep_supervision=True):
        return build_from_nnunet_kwargs(
            configuration_manager.network_arch_init_kwargs, num_input_channels, num_output_channels,
            enable_deep_supervision, spiking=cls.SPIKING, T=cls.T, neuron=cls.NEURON, tau=cls.TAU,
            v_threshold=cls.V_THRESHOLD)

    def configure_optimizers(self):
        if self.OPTIMIZER == "sgd":
            return super().configure_optimizers()
        optimizer = torch.optim.AdamW(self.network.parameters(), lr=1e-3, weight_decay=1e-4)
        self.initial_lr = 1e-3
        return optimizer, PolyLRScheduler(optimizer, self.initial_lr, self.num_epochs)

    def on_train_start(self):
        super().on_train_start()
        self.print_to_log_file(f"U-Net2D: spiking={self.SPIKING} T={self.T if self.SPIKING else 1} "
                               f"neuron={self.NEURON if self.SPIKING else 'LeakyReLU'} optimizer={self.OPTIMIZER}")


class nnUNetTrainerANNTwin(_UNet2DTrainer):
    SPIKING = False
    T = 1


# Spiking variants. nnU-Net looks classes up by name in this module's namespace,
# so generated classes are found exactly like hand-written ones.
for _neuron in ("lif", "if", "plif"):
    for _T in (1, 2, 4, 8):
        for _opt in ("sgd", "adamw"):
            _name = f"nnUNetTrainerSNN_{_neuron.upper()}_T{_T}" + ("_AdamW" if _opt == "adamw" else "")
            globals()[_name] = type(_name, (_UNet2DTrainer,), {"SPIKING": True, "T": _T, "NEURON": _neuron,
                                                                "OPTIMIZER": _opt, "BATCH_DIVISOR": 2 if _T >= 8 else 1})
del _neuron, _T, _opt, _name
