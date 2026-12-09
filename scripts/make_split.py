"""Write a fixed, seeded patient-level split to nnU-Net's splits_final.json (fold 0).

Every model trains on the same patients and is scored on the same held-out patients. Splitting by
patient (not by slice) keeps near-identical neighbouring slices from leaking into validation.
"""
import argparse
import json
import os
import sys
from os.path import join

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from snnseg.common import load_config, preprocessed_dir, raw_dir  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--force", action="store_true", help="overwrite an existing split")
    args = ap.parse_args()
    cfg = load_config(args.config)

    cases = sorted(f[:-len(".nii.gz")] for f in os.listdir(join(raw_dir(cfg), "labelsTr"))
                   if f.endswith(".nii.gz") and not f.startswith("."))
    rng = np.random.default_rng(cfg["split"]["seed"])
    perm = rng.permutation(len(cases))
    n_val = int(round(cfg["split"]["val_fraction"] * len(cases)))
    val = sorted(cases[i] for i in perm[:n_val])
    train = sorted(cases[i] for i in perm[n_val:])

    out = join(preprocessed_dir(cfg), "splits_final.json")
    if os.path.isfile(out) and not args.force:
        with open(out) as f:
            old = json.load(f)
        if old and old[0]["val"] == val and old[0]["train"] == train:
            print(f"{out} already holds this split ({len(train)} train / {len(val)} val).")
            return
        raise SystemExit(f"{out} exists with a different split. Use --force to overwrite "
                         "(only before any model is trained).")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as f:
        json.dump([{"train": train, "val": val}], f, indent=1)
    print(f"Wrote {out}: {len(train)} train / {len(val)} val patients (seed {cfg['split']['seed']}).")


if __name__ == "__main__":
    main()
