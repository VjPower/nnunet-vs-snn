"""Cost of every trained model: parameters, training time/memory, inference time/memory,
operations (MACs / SOPs), firing rates and estimated energy.

Operations and firing rates are measured during real sliding-window inference on validation
patients (no test-time mirroring), so the SNN's data-dependent sparsity is captured.

Output: results/cost/<model>.json and results/cost/summary_cost.json
"""
import argparse
import json
import os
import statistics
import sys
import time
from os.path import isfile, join

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from snnseg import opcount  # noqa: E402
from snnseg.common import (available_models, fold_dir, get_device, image_files, load_config, make_predictor,  # noqa: E402
                           read_volume, results_dir, val_cases)


def train_stats(cfg, model):
    p = join(fold_dir(cfg, model), "train_stats.json")
    if not isfile(p):
        return {}
    recs = json.load(open(p))
    secs = [r["seconds"] for r in recs]
    out = {"epochs_logged": len(recs), "epoch_seconds_median": statistics.median(secs),
           "train_hours_total": sum(secs) / 3600, "train_batch_size": recs[-1]["batch_size"]}
    mem = [r["peak_mem_gb"] for r in recs if "peak_mem_gb" in r]
    if mem:
        out["train_peak_mem_gb"] = max(mem)
    return out


def autocast_ctx(device):
    return torch.autocast("cuda", enabled=True) if device.type == "cuda" else torch.autocast("cpu", enabled=False)


@torch.inference_mode()
def patch_latency(net, n_in, patch, device, reps):
    net.eval()
    x = torch.randn(1, n_in, *patch, device=device)
    with autocast_ctx(device):
        for _ in range(3):
            net(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            base = torch.cuda.memory_allocated()
        t0 = time.perf_counter()
        for _ in range(reps):
            net(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
    out = {"patch_latency_ms": (time.perf_counter() - t0) / reps * 1000, "patch_size": list(patch)}
    if device.type == "cuda":
        out["infer_peak_activation_mem_gb"] = (torch.cuda.max_memory_allocated() - base) / 1024 ** 3
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--models", nargs="*", default=None)
    ap.add_argument("--n_cases", type=int, default=None)
    ap.add_argument("--latency_reps", type=int, default=50)
    args = ap.parse_args()
    cfg = load_config(args.config)
    opcount.E_MAC_PJ, opcount.E_AC_PJ = cfg["energy"]["e_mac_pj"], cfg["energy"]["e_ac_pj"]
    device = get_device()
    out_dir = results_dir() / "cost"
    out_dir.mkdir(parents=True, exist_ok=True)
    n_cases = args.n_cases or cfg["energy"]["n_cases"]
    cases = val_cases(cfg)[:n_cases]

    summary_path = out_dir / "summary_cost.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
    for model in available_models(cfg, args.models):
        print(f"[{model}] measuring cost on {len(cases)} validation patients ...", flush=True)
        pred = make_predictor(cfg, model, device, use_mirroring=False)
        net = pred.network
        res = {"model": model, "trainer": cfg["models"][model]["trainer"],
               "params": opcount.count_params(net), **train_stats(cfg, model)}

        # Network-only latency on one patch (batch 1), weights loaded.
        net.load_state_dict(pred.list_of_parameters[0])
        net.to(device)
        n_in = len(pred.dataset_json["channel_names"])
        res.update(patch_latency(net, n_in, pred.configuration_manager.patch_size, device, args.latency_reps))

        counter = opcount.OpCounter(net)
        per_case, wall = [], []
        for case in cases:
            img, props = read_volume(image_files(cfg, case))
            counter.reset()
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            pred.predict_single_npy_array(img, props)
            if device.type == "cuda":
                torch.cuda.synchronize()
            wall.append(time.perf_counter() - t0)
            per_case.append(counter.summary())
        counter.remove()

        calls = np.array([c["forward_calls"] for c in per_case], dtype=float)
        for key in ("macs", "sops", "energy_mJ", "dense_equiv_macs_of_spiking_layers"):
            vals = np.array([c[key] for c in per_case])
            res[f"{key}_per_volume"] = float(vals.mean())
            res[f"{key}_per_patch"] = float((vals / calls).mean())
        res["patches_per_volume"] = float(calls.mean())
        res["n_cases_measured"] = len(cases)
        res["volume_seconds_mean"] = float(np.mean(wall))
        if per_case[0]["firing_rate"] is not None:
            res["firing_rate"] = float(np.mean([c["firing_rate"] for c in per_case]))
            layers = per_case[0]["firing_rate_per_layer"].keys()
            res["firing_rate_per_layer"] = {k: float(np.mean([c["firing_rate_per_layer"][k] for c in per_case]))
                                            for k in layers}
        (out_dir / f"{model}.json").write_text(json.dumps(res, indent=1))
        summary[model] = {k: v for k, v in res.items() if k != "firing_rate_per_layer"}
        print(f"[{model}] params={res['params'] / 1e6:.2f}M  MACs/vol={res['macs_per_volume'] / 1e9:.1f}G  "
              f"SOPs/vol={res['sops_per_volume'] / 1e9:.1f}G  energy/vol={res['energy_mJ_per_volume']:.1f} mJ  "
              f"firing={res.get('firing_rate', float('nan')):.4f}  {res['volume_seconds_mean']:.2f} s/vol", flush=True)
        del pred, net
        if device.type == "cuda":
            torch.cuda.empty_cache()
    summary_path.write_text(json.dumps(summary, indent=1))
    print(f"Wrote {summary_path}")


if __name__ == "__main__":
    main()
