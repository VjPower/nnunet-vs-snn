"""Write a tiny BraTS-shaped dataset in nnU-Net format (for the CPU smoke test only).

Each case: 4 sequences on a small "brain" ellipsoid with a nested tumour
(edema 1 > non-enhancing 2 > enhancing 3), in $nnUNet_raw/Dataset001_BrainTumour.
"""
import json
import os
import sys

import numpy as np
import SimpleITK as sitk

N = int(sys.argv[1]) if len(sys.argv) > 1 else 12
SHAPE = (20, 56, 48)  # z, y, x
out = os.path.join(os.environ["nnUNet_raw"], "Dataset001_BrainTumour")
os.makedirs(os.path.join(out, "imagesTr"), exist_ok=True)
os.makedirs(os.path.join(out, "labelsTr"), exist_ok=True)
rng = np.random.default_rng(0)
zz, yy, xx = np.meshgrid(*[np.linspace(-1, 1, s) for s in SHAPE], indexing="ij")
brain = (zz / 0.9) ** 2 + (yy / 0.85) ** 2 + (xx / 0.85) ** 2 < 1

for i in range(1, N + 1):
    c = rng.uniform(-0.3, 0.3, 3)
    r = (zz - c[0]) ** 2 + (yy - c[1]) ** 2 + (xx - c[2]) ** 2
    rad = rng.uniform(0.25, 0.4)
    seg = np.zeros(SHAPE, np.uint8)
    seg[(r < rad ** 2) & brain] = 1
    seg[r < (0.6 * rad) ** 2] = 2
    seg[(r < (0.45 * rad) ** 2) & (r > (0.2 * rad) ** 2)] = 3
    case = f"BRATS_{i:03d}"
    means = [(100, 180, 150, 220), (300, 280, 260, 240), (200, 210, 190, 400), (150, 260, 240, 230)]
    for ch in range(4):
        img = np.zeros(SHAPE, np.float32)
        for lab in range(4):
            img[seg == lab] = means[ch][lab]
        img = (img + rng.normal(0, 15, SHAPE)) * brain
        im = sitk.GetImageFromArray(img.astype(np.float32))
        im.SetSpacing((1.0, 1.0, 1.0))
        sitk.WriteImage(im, os.path.join(out, "imagesTr", f"{case}_{ch:04d}.nii.gz"))
    lb = sitk.GetImageFromArray(seg)
    lb.SetSpacing((1.0, 1.0, 1.0))
    sitk.WriteImage(lb, os.path.join(out, "labelsTr", f"{case}.nii.gz"))

json.dump({"channel_names": {"0": "FLAIR", "1": "T1w", "2": "t1gd", "3": "T2w"},
           "labels": {"background": 0, "edema": 1, "non-enhancing tumor": 2, "enhancing tumour": 3},
           "numTraining": N, "file_ending": ".nii.gz"}, open(os.path.join(out, "dataset.json"), "w"), indent=1)
print(f"Wrote {N} synthetic cases to {out}")
