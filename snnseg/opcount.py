"""Count operations, spikes and estimated energy during real inference.

Forward hooks on every Conv2d / ConvTranspose2d classify each layer call by its input:
  * analog input  -> multiply-accumulates (MACs), dense count.
  * binary input  -> synaptic operations (SOPs, accumulate-only): only active (spiking) inputs do work.
    The SOP count is exact: each input spike is counted once per output it reaches.
Hooks on spiking neurons record spikes and neuron-timesteps, giving firing rates per layer.

BatchNorm is not counted: at inference it folds into the preceding conv. Neuron membrane updates
are not counted either, the usual simplification in the SNN energy literature.

Energy (45 nm CMOS, Horowitz 2014): E = 4.6 pJ x MACs + 0.9 pJ x SOPs.
This is a hardware-independent estimate; on a GPU the SNN saves nothing, the saving needs
neuromorphic hardware such as Loihi.
"""
from __future__ import annotations

from collections import defaultdict

import torch
import torch.nn.functional as F
from torch import nn

E_MAC_PJ = 4.6
E_AC_PJ = 0.9


def _is_binary(t: torch.Tensor) -> bool:
    return bool(((t == 0) | (t == 1)).all())


def _conv_macs(m: nn.Conv2d, inp: torch.Tensor, out: torch.Tensor) -> float:
    kh, kw = m.kernel_size
    return float(out.numel()) * (m.in_channels // m.groups) * kh * kw


def _convT_macs(m: nn.ConvTranspose2d, inp: torch.Tensor) -> float:
    kh, kw = m.kernel_size
    return float(inp.numel()) * (m.out_channels // m.groups) * kh * kw


def _conv_sops(m: nn.Conv2d, inp: torch.Tensor) -> float:
    """Exact accumulate count for a binary input: sum over outputs of active inputs in the receptive field."""
    assert m.groups == 1
    active = inp.float().sum(1, keepdim=True)  # active input channels per position
    ones = torch.ones(1, 1, *m.kernel_size, device=inp.device)
    per_out = F.conv2d(active, ones, stride=m.stride, padding=m.padding, dilation=m.dilation)
    return float(per_out.sum()) * m.out_channels


def _convT_sops(m: nn.ConvTranspose2d, inp: torch.Tensor) -> float:
    kh, kw = m.kernel_size
    return float(inp.sum()) * (m.out_channels // m.groups) * kh * kw


class OpCounter:
    def __init__(self, model: nn.Module):
        self.model = model
        self.handles = []
        self.reset()
        names = {m: n for n, m in model.named_modules()}
        for m in model.modules():
            if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
                self.handles.append(m.register_forward_hook(self._conv_hook(names[m])))
            elif _is_spiking_neuron(m):
                self.handles.append(m.register_forward_hook(self._neuron_hook(names[m])))
        self.handles.append(model.register_forward_hook(self._count_call))

    def _count_call(self, m, args, out):
        self.forward_calls += 1

    def reset(self):
        self.macs = 0.0
        self.sops = 0.0
        self.dense_equiv_macs = 0.0  # what the spike-driven layers would cost if run densely
        self.spikes = defaultdict(float)
        self.neuron_steps = defaultdict(float)
        self.forward_calls = 0

    def _conv_hook(self, name):
        def hook(m, args, out):
            x = args[0]
            dense = _convT_macs(m, x) if isinstance(m, nn.ConvTranspose2d) else _conv_macs(m, x, out)
            if _is_binary(x):
                self.sops += _convT_sops(m, x) if isinstance(m, nn.ConvTranspose2d) else _conv_sops(m, x)
                self.dense_equiv_macs += dense
            else:
                self.macs += dense
        return hook

    def _neuron_hook(self, name):
        def hook(m, args, out):
            self.spikes[name] += float(out.sum())
            self.neuron_steps[name] += float(out.numel())
        return hook

    def remove(self):
        for h in self.handles:
            h.remove()
        self.handles = []

    def summary(self) -> dict:
        total_spikes = sum(self.spikes.values())
        total_steps = sum(self.neuron_steps.values())
        return {
            "forward_calls": self.forward_calls,
            "macs": self.macs,
            "sops": self.sops,
            "dense_equiv_macs_of_spiking_layers": self.dense_equiv_macs,
            "energy_mJ": (E_MAC_PJ * self.macs + E_AC_PJ * self.sops) * 1e-9,
            "firing_rate": (total_spikes / total_steps) if total_steps else None,
            "firing_rate_per_layer": {k: self.spikes[k] / self.neuron_steps[k] for k in self.spikes},
        }


def _is_spiking_neuron(m: nn.Module) -> bool:
    try:
        from spikingjelly.activation_based.neuron import BaseNode
    except ImportError:
        return False
    return isinstance(m, BaseNode)


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
