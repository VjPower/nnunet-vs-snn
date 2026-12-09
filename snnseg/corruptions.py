"""MRI corruptions for the robustness study (Idea 2).

All functions take a raw multi-sequence volume `x` of shape (C, Z, Y, X) as SimpleITK/nnU-Net load it
(C = FLAIR, T1, T1-Gd, T2 for MSD Task01; Z is the axial slice axis) and return a corrupted copy.
Corruptions are applied to raw intensities, before nnU-Net's own normalisation, as they would be
in a real scan. The volumes are skull-stripped, so every corruption is confined to the brain mask
(voxels where any sequence is non-zero) and the background stays zero; this keeps nnU-Net's
crop-to-brain and masked z-scoring identical to the clean case, so we measure the corruption and
not a change in preprocessing.

Five severities per corruption, as in ImageNet-C. Formulations follow MONAI's
RandRicianNoise / RandBiasField / GibbsNoise, implemented here with explicit, seeded parameters
so that every model sees exactly the same corrupted volume.

    rician   Rician noise: |x + n1 + i*n2|, n ~ N(0, sigma), sigma = s * mean brain intensity of that sequence.
    bias     Smooth multiplicative bias field exp(sum c_ijk P_i(z) P_j(y) P_k(x)), Legendre degree 3,
             coefficients ~ U(-c, c), one field per sequence.
    gibbs    Gibbs ringing: keep only the central fraction f of k-space in-plane (per axial slice).
    missing  One sequence absent: its channel is zero-filled. After nnU-Net's z-scoring this is the
             same as imputing the brain mean.
"""
from __future__ import annotations

import numpy as np
from numpy.polynomial import legendre

SEQUENCES = ("FLAIR", "T1", "T1Gd", "T2")


def brain_mask(x: np.ndarray) -> np.ndarray:
    return (x != 0).any(0)


def rician(x, s, rng):
    m = brain_mask(x)
    out = x.astype(np.float32).copy()
    for c in range(x.shape[0]):
        vals = x[c][m]
        sigma = s * float(vals.mean()) if vals.size else 0.0
        n1 = rng.normal(0, sigma, size=x[c].shape).astype(np.float32)
        n2 = rng.normal(0, sigma, size=x[c].shape).astype(np.float32)
        out[c] = np.sqrt((x[c] + n1) ** 2 + n2 ** 2)
    out[:, ~m] = 0
    return out


def _legendre_field(shape, coeff_mag, rng, degree=3):
    grids = [np.linspace(-1, 1, n) for n in shape]
    # Evaluate each 1D Legendre basis P_0..P_degree on its axis.
    basis = [np.stack([legendre.legval(g, np.eye(degree + 1)[i]) for i in range(degree + 1)]) for g in grids]
    log_field = np.zeros(shape, dtype=np.float64)
    for i in range(degree + 1):
        for j in range(degree + 1 - i):
            for k in range(degree + 1 - i - j):
                c = rng.uniform(-coeff_mag, coeff_mag)
                log_field += c * basis[0][i][:, None, None] * basis[1][j][None, :, None] * basis[2][k][None, None, :]
    return np.exp(log_field).astype(np.float32)


def bias(x, c, rng):
    m = brain_mask(x)
    out = x.astype(np.float32).copy()
    for ch in range(x.shape[0]):
        out[ch] = x[ch] * _legendre_field(x.shape[1:], c, rng)
    out[:, ~m] = 0
    return out


def gibbs(x, f, rng=None):
    """Truncate k-space in-plane (axes Y, X) to the central fraction f, per axial slice."""
    m = brain_mask(x)
    out = np.empty(x.shape, dtype=np.float32)
    ny, nx = x.shape[2:]
    ky = np.abs(np.fft.fftshift(np.fft.fftfreq(ny)))[:, None] <= f / 2
    kx = np.abs(np.fft.fftshift(np.fft.fftfreq(nx)))[None, :] <= f / 2
    keep = ky & kx
    for c in range(x.shape[0]):
        k = np.fft.fftshift(np.fft.fft2(x[c].astype(np.float32), axes=(-2, -1)), axes=(-2, -1))
        k *= keep
        out[c] = np.abs(np.fft.ifft2(np.fft.ifftshift(k, axes=(-2, -1)), axes=(-2, -1)))
    out[:, ~m] = 0
    return out


def missing(x, channel, rng=None):
    out = x.astype(np.float32).copy()
    out[int(channel)] = 0
    return out


CORRUPTIONS = {"rician": rician, "bias": bias, "gibbs": gibbs, "missing": missing}


def apply(x: np.ndarray, kind: str, level, seed: int) -> np.ndarray:
    if kind == "clean":
        return x.astype(np.float32)
    return CORRUPTIONS[kind](x, level, np.random.default_rng(seed))
