"""Idea 2: Dice under corrupted and incomplete MRI, for every trained model in the config.

For each validation patient and each condition (clean, 3 corruptions x 5 severities, 4 missing
sequences) the corrupted volume is generated once, with a seed fixed by (patient, corruption,
severity), and fed to every model, so all models see identical inputs.

Relative robustness = corrupted Dice / clean Dice (clean scored the same way, without mirroring).

Output: results/robustness/rows.csv (one row per model x patient x condition; the run resumes
from it if interrupted). Summaries and plots come from scripts/analyze.py.
"""
import argparse
import csv
import os
import sys
import time
import zlib

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from snnseg import corruptions  # noqa: E402
from snnseg.common import (available_models, get_device, image_files, label_file, load_config,  # noqa: E402
                           make_predictor, read_label, read_volume, results_dir, val_cases)
from snnseg.metrics import case_metrics  # noqa: E402

FIELDS = ["model", "case", "corruption", "level", "dice_WT", "dice_TC", "dice_ET", "dice_mean",
          "hd95_WT", "hd95_TC", "hd95_ET"]


def conditions(cfg):
    yield "clean", 0
    for kind, levels in cfg["robustness"]["corruptions"].items():
        for lv in levels:
            yield kind, lv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--models", nargs="*", default=None)
    ap.add_argument("--n_cases", type=int, default=None)
    ap.add_argument("--hd95", action="store_true", help="also compute HD95 (slower)")
    ap.add_argument("--force", action="store_true", help="run even if robustness.enabled is false")
    args = ap.parse_args()
    cfg = load_config(args.config)
    rcfg = cfg["robustness"]
    if not rcfg.get("enabled", True) and not args.force:
        print("Robustness study disabled (robustness.enabled: false); skipping. Use --force to run it.", flush=True)
        return
    device = get_device()

    models = available_models(cfg, args.models or rcfg["models"])
    if not models:
        raise SystemExit("No trained models found for the robustness study.")
    cases = val_cases(cfg)
    n = args.n_cases or rcfg.get("n_cases")
    if n:
        cases = cases[:n]
    conds = list(conditions(cfg))
    print(f"Robustness: models={models}, {len(cases)} patients, {len(conds)} conditions", flush=True)

    out_dir = results_dir() / "robustness"
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "rows.csv"
    done = set()
    if path.exists():
        with open(path) as f:
            for r in csv.DictReader(f):
                done.add((r["model"], r["case"], r["corruption"], str(r["level"])))
    new_file = not path.exists()
    fh = open(path, "a", newline="")
    writer = csv.DictWriter(fh, fieldnames=FIELDS)
    if new_file:
        writer.writeheader()

    predictors = {m: make_predictor(cfg, m, device, use_mirroring=rcfg["use_mirroring"]) for m in models}
    t_start = time.time()
    for ci, case in enumerate(cases):
        todo = [(k, lv) for k, lv in conds if any((m, case, k, str(lv)) not in done for m in models)]
        if not todo:
            continue
        img, props = read_volume(image_files(cfg, case))
        gt, spacing = read_label(label_file(cfg, case))
        for kind, lv in todo:
            seed = zlib.crc32(f"{case}|{kind}|{lv}".encode())
            x = corruptions.apply(img, kind, lv, seed)
            for m in models:
                if (m, case, kind, str(lv)) in done:
                    continue
                seg = predictors[m].predict_single_npy_array(x, props)
                met = case_metrics(seg, gt, spacing, with_hd95=args.hd95)
                writer.writerow({"model": m, "case": case, "corruption": kind, "level": lv,
                                 **{k: met.get(k, "") for k in FIELDS[4:]}})
            fh.flush()
        el = time.time() - t_start
        print(f"  {ci + 1}/{len(cases)} {case}  ({el / 60:.1f} min elapsed)", flush=True)
        if device.type == "cuda":
            torch.cuda.empty_cache()
    fh.close()
    print(f"Wrote {path}")


if __name__ == "__main__":
    main()
