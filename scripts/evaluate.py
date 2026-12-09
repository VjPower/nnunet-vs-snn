"""Score each trained model's validation predictions: Dice and HD95 for WT / TC / ET, per patient, in 3D.

nnU-Net writes these predictions at the end of training (fold_0/validation/*.nii.gz): every
patient's 2D slice predictions restacked into a volume, with nnU-Net's default test-time mirroring.

Output: results/metrics/<model>_val.csv (one row per patient) and results/metrics/summary_val.json
"""
import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from os.path import isfile, join

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from snnseg.common import available_models, fold_dir, label_file, load_config, read_label, results_dir, val_cases  # noqa: E402
from snnseg.metrics import case_metrics  # noqa: E402


def _score(args):
    case, pred_path, gt_path = args
    pred, _ = read_label(pred_path)
    gt, spacing = read_label(gt_path)
    return {"case": case, **case_metrics(pred, gt, spacing)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--models", nargs="*", default=None)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    args = ap.parse_args()
    cfg = load_config(args.config)
    out_dir = results_dir() / "metrics"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "summary_val.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}

    cases = val_cases(cfg)
    for model in available_models(cfg, args.models):
        vdir = join(fold_dir(cfg, model), "validation")
        jobs = [(c, join(vdir, f"{c}.nii.gz"), label_file(cfg, c)) for c in cases]
        missing = [j[0] for j in jobs if not isfile(j[1])]
        if missing:
            print(f"[{model}] {len(missing)} validation predictions missing (e.g. {missing[0]}). "
                  f"Run: nnUNetv2_train {cfg['dataset_id']} {cfg['configuration']} {cfg['fold']} "
                  f"-tr {cfg['models'][model]['trainer']} --val   -- skipping.")
            continue
        with ProcessPoolExecutor(args.workers) as ex:
            rows = list(ex.map(_score, jobs, chunksize=2))
        df = pd.DataFrame(rows).sort_values("case")
        df.to_csv(out_dir / f"{model}_val.csv", index=False)
        summary[model] = {k: float(df[k].mean()) for k in df.columns if k != "case"}
        summary[model]["n_cases"] = len(df)
        print(f"[{model}] n={len(df)}  " + "  ".join(f"{k}={summary[model][k]:.4f}" for k in
                                                     ("dice_WT", "dice_TC", "dice_ET", "dice_mean")))
    summary_path.write_text(json.dumps(summary, indent=1))
    print(f"Wrote {summary_path}")


if __name__ == "__main__":
    main()
