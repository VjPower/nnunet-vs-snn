"""A 2D U-Net that mirrors nnU-Net's PlainConvUNet, in a spiking and a non-spiking form.

Layout (taken from the nnU-Net plans, so depth, channels, kernels and strides match nnU-Net 2D):

    encoder stage s : n_conv_per_stage[s] x [conv -> BN -> act]   (first conv of a stage strides down)
    decoder stage s : transposed conv -> BN -> act, concat skip, n_conv_per_stage_decoder[s] x [conv -> BN -> act]
    seg layers      : 1x1 conv per decoder stage (deep supervision), as in nnU-Net

`act` is a spiking neuron (LIF / IF / PLIF from SpikingJelly) when `spiking=True`, and
LeakyReLU(0.01) (nnU-Net's nonlinearity) when `spiking=False` (the "ANN twin" control).

Differences from nnU-Net's PlainConvUNet, all forced by spiking or needed for a clean control:
  * BatchNorm instead of InstanceNorm. BN can be folded into the conv weights at inference, so the
    deployed SNN stays spike-driven; InstanceNorm needs per-image statistics at run time.
  * BN + act after each transposed conv, so decoder convs receive spikes rather than analog values.
The ANN twin has exactly the same changes, so ANN twin vs SNN isolates the effect of spiking alone,
while nnU-Net 2D vs SNN is the comparison against the real, unmodified baseline.

Time handling ("direct encoding"): the 2D slice is presented for T timesteps. Because the input is
identical at every step, the first conv + BN is computed once and its output is repeated T times
before the first spiking layer. The segmentation output is the mean over T of the 1x1 readout conv
applied to the last spike layer (a non-spiking readout, standard for directly trained SNNs).
Tensors inside the network are [T, B, C, H, W].
"""
from __future__ import annotations

from typing import List, Sequence

import torch
from torch import nn

NEURON_TYPES = ("lif", "if", "plif")


def make_neuron(kind: str, tau: float = 2.0, v_threshold: float = 1.0, detach_reset: bool = True) -> nn.Module:
    from spikingjelly.activation_based import neuron, surrogate

    common = dict(v_threshold=v_threshold, v_reset=0.0, surrogate_function=surrogate.ATan(),
                  detach_reset=detach_reset, step_mode="m")
    if kind == "lif":
        return neuron.LIFNode(tau=float(tau), **common)
    if kind == "if":
        return neuron.IFNode(**common)
    if kind == "plif":
        return neuron.ParametricLIFNode(init_tau=float(tau), **common)
    raise ValueError(f"unknown neuron type {kind!r}; choose from {NEURON_TYPES}")


def seq_apply(module: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """Apply a stateless 2D module to every timestep of a [T, B, ...] tensor."""
    T, B = x.shape[:2]
    y = module(x.flatten(0, 1))
    return y.unflatten(0, (T, B))


class Act(nn.Module):
    """Spiking neuron (multi-step) or LeakyReLU, operating on [T, B, ...]."""

    def __init__(self, spiking: bool, neuron: str, tau: float, v_threshold: float):
        super().__init__()
        self.spiking = spiking
        self.fn = make_neuron(neuron, tau, v_threshold) if spiking else nn.LeakyReLU(0.01, inplace=True)

    def forward(self, x):
        return self.fn(x) if self.spiking else seq_apply(self.fn, x)


class ConvUnit(nn.Module):
    """conv -> BN -> act on [T, B, C, H, W]."""

    def __init__(self, cin, cout, kernel, stride, bias, act_kwargs):
        super().__init__()
        kernel = tuple(kernel)
        stride = tuple(stride) if isinstance(stride, (list, tuple)) else (stride, stride)
        self.conv = nn.Conv2d(cin, cout, kernel, stride, padding=[(k - 1) // 2 for k in kernel], bias=bias)
        self.norm = nn.BatchNorm2d(cout, eps=1e-5, momentum=0.1, affine=True)
        self.act = Act(**act_kwargs)

    def forward(self, x):
        return self.act(seq_apply(nn.Sequential(self.conv, self.norm), x))

    def forward_stem(self, x: torch.Tensor, T: int):
        """x is a plain [B, C, H, W] image: compute conv + BN once, repeat over T, then fire."""
        y = self.norm(self.conv(x))
        return self.act(y.unsqueeze(0).expand(T, *y.shape).contiguous())


class Decoder(nn.Module):
    def __init__(self, features, kernel_sizes, strides, n_conv_dec, num_classes, bias, act_kwargs,
                 deep_supervision):
        super().__init__()
        self.deep_supervision = deep_supervision  # toggled by nnU-Net's set_deep_supervision_enabled
        n = len(features)
        self.transpconvs, self.up_norms, self.up_acts = nn.ModuleList(), nn.ModuleList(), nn.ModuleList()
        self.stages, self.seg_layers = nn.ModuleList(), nn.ModuleList()
        for s in range(1, n):
            below, skip = features[-s], features[-(s + 1)]
            st = tuple(strides[-s])
            self.transpconvs.append(nn.ConvTranspose2d(below, skip, st, st, bias=bias))
            self.up_norms.append(nn.BatchNorm2d(skip))
            self.up_acts.append(Act(**act_kwargs))
            convs = [ConvUnit(2 * skip, skip, kernel_sizes[-(s + 1)], 1, bias, act_kwargs)]
            convs += [ConvUnit(skip, skip, kernel_sizes[-(s + 1)], 1, bias, act_kwargs)
                      for _ in range(n_conv_dec[s - 1] - 1)]
            self.stages.append(nn.Sequential(*convs))
            self.seg_layers.append(nn.Conv2d(skip, num_classes, 1, 1, 0, bias=True))

    def forward(self, skips: List[torch.Tensor]):
        x = skips[-1]
        outs = []
        for s in range(len(self.stages)):
            x = self.up_acts[s](seq_apply(nn.Sequential(self.transpconvs[s], self.up_norms[s]), x))
            x = torch.cat((x, skips[-(s + 2)]), dim=2)
            x = self.stages[s](x)
            if self.deep_supervision or s == len(self.stages) - 1:
                outs.append(seq_apply(self.seg_layers[s], x).mean(0))  # readout: mean over T
        outs = outs[::-1]  # highest resolution first, as nnU-Net expects
        return outs if self.deep_supervision else outs[0]


class Encoder(nn.Module):
    def __init__(self, in_ch, features, kernel_sizes, strides, n_conv, bias, act_kwargs):
        super().__init__()
        self.stages = nn.ModuleList()
        cin = in_ch
        for s, f in enumerate(features):
            units = [ConvUnit(cin, f, kernel_sizes[s], strides[s], bias, act_kwargs)]
            units += [ConvUnit(f, f, kernel_sizes[s], 1, bias, act_kwargs) for _ in range(n_conv[s] - 1)]
            self.stages.append(nn.Sequential(*units))
            cin = f

    def forward(self, x: torch.Tensor, T: int):
        skips = []
        for s, stage in enumerate(self.stages):
            for i, unit in enumerate(stage):
                x = unit.forward_stem(x, T) if (s == 0 and i == 0) else unit(x)
            skips.append(x)
        return skips


class SpikingUNet2D(nn.Module):
    def __init__(self, input_channels: int, num_classes: int, features_per_stage: Sequence[int],
                 kernel_sizes, strides, n_conv_per_stage, n_conv_per_stage_decoder, conv_bias: bool = True,
                 spiking: bool = True, T: int = 4, neuron: str = "lif", tau: float = 2.0,
                 v_threshold: float = 1.0, deep_supervision: bool = True):
        super().__init__()
        if not spiking:
            T = 1  # a non-spiking net gains nothing from repeating identical input
        self.spiking, self.T, self.neuron = spiking, int(T), neuron
        act_kwargs = dict(spiking=spiking, neuron=neuron, tau=tau, v_threshold=v_threshold)
        self.encoder = Encoder(input_channels, features_per_stage, kernel_sizes, strides, n_conv_per_stage,
                               conv_bias, act_kwargs)
        self.decoder = Decoder(features_per_stage, kernel_sizes, strides, n_conv_per_stage_decoder, num_classes,
                               conv_bias, act_kwargs, deep_supervision)
        self.apply(_init_weights)

    def forward(self, x: torch.Tensor):
        if self.spiking:
            from spikingjelly.activation_based import functional
            functional.reset_net(self)  # every forward is an independent sample
        return self.decoder(self.encoder(x, self.T))


def _init_weights(m):
    # Same initialisation as nnU-Net (InitWeights_He(1e-2)).
    if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
        nn.init.kaiming_normal_(m.weight, a=1e-2)
        if m.bias is not None:
            nn.init.zeros_(m.bias)


def build_from_nnunet_kwargs(arch_kwargs: dict, num_input_channels: int, num_output_channels: int,
                             deep_supervision: bool, spiking: bool, T: int, neuron: str,
                             tau: float = 2.0, v_threshold: float = 1.0) -> SpikingUNet2D:
    """Build from nnU-Net's `network_arch_init_kwargs` (PlainConvUNet, 2D configuration)."""
    k = arch_kwargs
    conv_op = str(k.get("conv_op", ""))
    if "Conv2d" not in conv_op:
        raise ValueError(f"SpikingUNet2D only supports the 2d configuration, got conv_op={conv_op}")
    n = k["n_stages"]

    def per_stage(v, m):
        return list(v) if isinstance(v, (list, tuple)) else [v] * m

    return SpikingUNet2D(
        input_channels=num_input_channels,
        num_classes=num_output_channels,
        features_per_stage=per_stage(k["features_per_stage"], n),
        kernel_sizes=[list(x) for x in k["kernel_sizes"]],
        strides=[list(x) for x in k["strides"]],
        n_conv_per_stage=per_stage(k["n_conv_per_stage"], n),
        n_conv_per_stage_decoder=per_stage(k["n_conv_per_stage_decoder"], n - 1),
        conv_bias=bool(k.get("conv_bias", True)),
        spiking=spiking, T=T, neuron=neuron, tau=tau, v_threshold=v_threshold,
        deep_supervision=deep_supervision,
    )
