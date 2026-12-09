"""BraTS region metrics, computed per patient on the full 3D volume.

MSD Task01 labels: 0 background, 1 edema, 2 non-enhancing tumour, 3 enhancing tumour.
Evaluation regions (BraTS convention):
    WT whole tumour     = {1, 2, 3}
    TC tumour core      = {2, 3}
    ET enhancing tumour = {3}

Empty-region conventions (as in the BraTS evaluation):
    both empty          -> Dice 1, HD95 0
    exactly one empty   -> Dice 0, HD95 = EMPTY_HD95 (373.13 mm, the BraTS volume diagonal)
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage

REGIONS = {"WT": (1, 2, 3), "TC": (2, 3), "ET": (3,)}
EMPTY_HD95 = 373.13


def region_mask(seg: np.ndarray, labels) -> np.ndarray:
    return np.isin(seg, labels)


def dice(pred: np.ndarray, gt: np.ndarray) -> float:
    p, g = pred.sum(), gt.sum()
    if p == 0 and g == 0:
        return 1.0
    return float(2.0 * np.logical_and(pred, gt).sum() / (p + g))


def _surface(mask: np.ndarray) -> np.ndarray:
    return mask & ~ndimage.binary_erosion(mask, structure=ndimage.generate_binary_structure(mask.ndim, 1),
                                          border_value=0)


def hd95(pred: np.ndarray, gt: np.ndarray, spacing) -> float:
    """Symmetric 95th-percentile Hausdorff distance in mm (max of the two directed 95th percentiles)."""
    if not pred.any() and not gt.any():
        return 0.0
    if not pred.any() or not gt.any():
        return EMPTY_HD95
    # Crop to the joint bounding box (+margin) so the distance transforms stay cheap.
    idx = np.argwhere(pred | gt)
    lo = np.maximum(idx.min(0) - 2, 0)
    hi = idx.max(0) + 3
    sl = tuple(slice(a, b) for a, b in zip(lo, hi))
    p, g = pred[sl], gt[sl]
    sp, sg = _surface(p), _surface(g)
    dt_g = ndimage.distance_transform_edt(~sg, sampling=spacing)
    dt_p = ndimage.distance_transform_edt(~sp, sampling=spacing)
    d_pg = dt_g[sp]  # pred surface -> gt surface
    d_gp = dt_p[sg]
    return float(max(np.percentile(d_pg, 95), np.percentile(d_gp, 95)))


def case_metrics(pred_seg: np.ndarray, gt_seg: np.ndarray, spacing, with_hd95: bool = True) -> dict:
    out = {}
    for name, labels in REGIONS.items():
        p, g = region_mask(pred_seg, labels), region_mask(gt_seg, labels)
        out[f"dice_{name}"] = dice(p, g)
        if with_hd95:
            out[f"hd95_{name}"] = hd95(p, g, spacing)
    out["dice_mean"] = float(np.mean([out[f"dice_{r}"] for r in REGIONS]))
    return out
