"""Fast CPU tests: metrics, corruptions, network shapes/gradients, op counting, trainer discovery."""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from snnseg import corruptions, metrics, opcount  # noqa: E402
from snnseg.spiking_unet import SpikingUNet2D  # noqa: E402

ARCH = dict(features_per_stage=[8, 16, 32], kernel_sizes=[[3, 3]] * 3, strides=[[1, 1], [2, 2], [2, 2]],
            n_conv_per_stage=[2, 2, 2], n_conv_per_stage_decoder=[2, 2], conv_bias=True)


def test_dice_hd95():
    a = np.zeros((10, 20, 20), bool)
    a[2:6, 5:10, 5:10] = True
    assert metrics.dice(a, a) == 1.0
    assert metrics.hd95(a, a, (1, 1, 1)) == 0.0
    b = np.roll(a, 3, axis=2)
    assert abs(metrics.hd95(a, b, (1, 1, 1)) - 3.0) < 1e-6
    assert abs(metrics.hd95(a, b, (1, 1, 2)) - 6.0) < 1e-6  # spacing respected (x axis)
    e = np.zeros_like(a)
    assert metrics.dice(e, e) == 1.0 and metrics.hd95(e, e, (1, 1, 1)) == 0.0
    assert metrics.dice(a, e) == 0.0 and metrics.hd95(a, e, (1, 1, 1)) == metrics.EMPTY_HD95
    seg = np.zeros((4, 4, 4), int)
    seg[0, 0, 0], seg[1, 1, 1], seg[2, 2, 2] = 1, 2, 3
    m = metrics.case_metrics(seg, seg, (1, 1, 1))
    assert m["dice_WT"] == m["dice_TC"] == m["dice_ET"] == m["dice_mean"] == 1.0
    pred = seg.copy()
    pred[2, 2, 2] = 2  # enhancing predicted as non-enhancing: WT, TC right, ET empty
    m = metrics.case_metrics(pred, seg, (1, 1, 1))
    assert m["dice_WT"] == 1.0 and m["dice_TC"] == 1.0 and m["dice_ET"] == 0.0


def test_corruptions():
    rng = np.random.default_rng(0)
    x = np.zeros((4, 12, 32, 32), np.float32)
    x[:, 2:10, 6:26, 6:26] = rng.uniform(100, 200, size=(4, 8, 20, 20))
    m = corruptions.brain_mask(x)
    for kind, lv in [("rician", 0.1), ("bias", 0.3), ("gibbs", 0.5), ("missing", 2)]:
        y = corruptions.apply(x, kind, lv, seed=1)
        assert y.shape == x.shape and y.dtype == np.float32
        assert np.all(y[:, ~m] == 0), kind  # background stays zero
        assert not np.allclose(y, x), kind
        assert np.array_equal(y, corruptions.apply(x, kind, lv, seed=1)), kind  # deterministic
    assert np.all(corruptions.apply(x, "missing", 2, 0)[2] == 0)
    # Severity is monotone for noise.
    e1 = np.abs(corruptions.apply(x, "rician", 0.03, 0) - x)[:, m].mean()
    e2 = np.abs(corruptions.apply(x, "rician", 0.15, 0) - x)[:, m].mean()
    assert e2 > e1


def _net(spiking, T=4, neuron="lif", ds=True):
    return SpikingUNet2D(4, 4, spiking=spiking, T=T, neuron=neuron, deep_supervision=ds, **ARCH)


def test_network_shapes_and_grads():
    x = torch.randn(2, 4, 32, 32)
    for spiking, neuron in [(True, "lif"), (True, "if"), (True, "plif"), (False, "lif")]:
        net = _net(spiking, neuron=neuron)
        out = net(x)
        assert [tuple(o.shape) for o in out] == [(2, 4, 32, 32), (2, 4, 16, 16)]
        sum(o.mean() for o in out).backward()
        g = net.encoder.stages[0][0].conv.weight.grad
        assert g is not None and torch.isfinite(g).all() and g.abs().sum() > 0, (spiking, neuron)
        net.decoder.deep_supervision = False
        net.eval()
        with torch.no_grad():
            o1, o2 = net(x), net(x)
        assert o1.shape == (2, 4, 32, 32)
        assert torch.equal(o1, o2), "state must be reset between forwards"


def test_opcount():
    x = torch.randn(1, 4, 32, 32)
    for spiking in (True, False):
        net = _net(spiking, ds=False).eval()
        c = opcount.OpCounter(net)
        with torch.no_grad():
            net(x)
        s = c.summary()
        c.remove()
        assert s["forward_calls"] == 1 and s["macs"] > 0
        if spiking:
            # Only the first conv sees analog input; everything downstream is spike-driven.
            first = net.encoder.stages[0][0].conv
            assert s["macs"] == 32 * 32 * first.out_channels * first.in_channels * 9
            assert s["sops"] > 0 and 0 < s["firing_rate"] < 1
            assert s["sops"] <= s["dense_equiv_macs_of_spiking_layers"] * 1.0001
        else:
            assert s["sops"] == 0 and s["firing_rate"] is None


def test_exact_sops():
    conv = torch.nn.Conv2d(2, 3, 3, padding=1, bias=False)
    s = torch.zeros(1, 2, 5, 5)
    s[0, 0, 2, 2] = 1  # interior spike reaches 9 positions x 3 output channels
    s[0, 1, 0, 0] = 1  # corner spike reaches 4 positions x 3 output channels
    assert opcount._conv_sops(conv, s) == (9 + 4) * 3


def test_trainer_discovery():
    os.environ["nnUNet_extTrainer"] = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                                   "nnunet_trainers")
    from nnunetv2.utilities.find_objects import recursive_find_trainer_class_by_name as find
    for name in ["nnUNetTrainerBaseline", "nnUNetTrainerANNTwin", "nnUNetTrainerSNN_LIF_T4",
                 "nnUNetTrainerSNN_PLIF_T8", "nnUNetTrainerSNN_IF_T2_AdamW"]:
        assert find(name).__name__ == name


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f()
            print("ok", k)
