"""Reproducible environmental corruptions on uint8 NHWC image batches.

Inspired by the common-corruption benchmark of Hendrycks & Dietterich (2019) but
implemented independently; NOT the official CIFAR-10-C data. Every function is
deterministic given ``seed`` and returns a new uint8 array of the same shape.
"""
from __future__ import annotations

import cv2
import numpy as np

SEVERITIES = (1, 2, 3, 4, 5)

# Severity parameters (index 0 = severity 1). Chosen so that severity 5 is clearly
# harmful but images remain recognisable to a human at 32x32.
PARAMS = {
    "gaussian_noise": [0.04, 0.08, 0.12, 0.16, 0.20],         # std in [0,1] units
    "motion_blur": [3, 5, 7, 9, 11],                           # kernel length (px)
    "low_light": [(0.60, 0.02), (0.45, 0.03), (0.32, 0.04),    # (brightness scale,
                  (0.22, 0.05), (0.15, 0.06)],                 #  read-noise std)
    "contrast": [0.60, 0.45, 0.30, 0.20, 0.12],                # contrast factor
    "occlusion": [0.10, 0.20, 0.30, 0.40, 0.50],               # occluded area fraction
}
CORRUPTIONS = tuple(PARAMS)


def _check(x: np.ndarray, severity: int) -> None:
    if x.dtype != np.uint8 or x.ndim != 4 or x.shape[-1] != 3:
        raise ValueError("expected uint8 array of shape (N, H, W, 3)")
    if severity not in SEVERITIES:
        raise ValueError(f"severity must be in {SEVERITIES}, got {severity}")


def _to_u8(xf: np.ndarray) -> np.ndarray:
    return np.clip(np.rint(xf * 255.0), 0, 255).astype(np.uint8)


def gaussian_noise(x, severity, rng):
    s = PARAMS["gaussian_noise"][severity - 1]
    return _to_u8(x / 255.0 + rng.normal(0.0, s, x.shape))


def _line_kernel(length: int, angle_deg: float) -> np.ndarray:
    k = np.zeros((length, length), np.float32)
    k[length // 2, :] = 1.0
    rot = cv2.getRotationMatrix2D((length / 2 - 0.5, length / 2 - 0.5), angle_deg, 1.0)
    k = cv2.warpAffine(k, rot, (length, length))
    return k / max(k.sum(), 1e-6)


def motion_blur(x, severity, rng):
    length = PARAMS["motion_blur"][severity - 1]
    angles = rng.uniform(0.0, 180.0, len(x))
    out = np.empty_like(x)
    for i in range(len(x)):
        out[i] = cv2.filter2D(x[i], -1, _line_kernel(length, angles[i]), borderType=cv2.BORDER_REFLECT)
    return out


def low_light(x, severity, rng):
    """Darken (scale + gamma) and add signal-dependent and read noise, as a dim sensor would."""
    scale, read = PARAMS["low_light"][severity - 1]
    xf = (x / 255.0) * scale
    xf = xf ** 1.2
    shot = rng.normal(0.0, 1.0, x.shape) * np.sqrt(np.maximum(xf, 0.0) * 0.01)
    return _to_u8(xf + shot + rng.normal(0.0, read, x.shape))


def contrast(x, severity, rng):
    c = PARAMS["contrast"][severity - 1]
    xf = x / 255.0
    mean = xf.mean(axis=(1, 2, 3), keepdims=True)
    return _to_u8((xf - mean) * c + mean)


def occlusion(x, severity, rng):
    """One grey rectangle per image covering the given fraction of the area."""
    frac = PARAMS["occlusion"][severity - 1]
    n, h, w, _ = x.shape
    out = x.copy()
    aspect = rng.uniform(0.5, 2.0, n)
    for i in range(n):
        area = frac * h * w
        rh = int(np.clip(round(np.sqrt(area * aspect[i])), 1, h))
        rw = int(np.clip(round(area / rh), 1, w))
        y0 = rng.integers(0, h - rh + 1)
        x0 = rng.integers(0, w - rw + 1)
        out[i, y0:y0 + rh, x0:x0 + rw, :] = 128
    return out


_FUNCS = {"gaussian_noise": gaussian_noise, "motion_blur": motion_blur,
          "low_light": low_light, "contrast": contrast, "occlusion": occlusion}


def corrupt(x: np.ndarray, name: str, severity: int, seed: int) -> np.ndarray:
    """Apply corruption ``name`` at ``severity`` (1-5). ``name == "clean"`` returns a copy."""
    if name == "clean":
        return x.copy()
    if name not in _FUNCS:
        raise ValueError(f"unknown corruption {name!r}; known: {CORRUPTIONS}")
    _check(x, severity)
    # Distinct, reproducible stream per (seed, corruption, severity).
    rng = np.random.default_rng([seed, CORRUPTIONS.index(name), severity])
    return _FUNCS[name](x, severity, rng)


def condition_list(types, severities) -> list[tuple[str, int]]:
    """``[("clean", 0)] + [(t, s) ...]``; used as the canonical condition order."""
    return [("clean", 0)] + [(t, s) for t in types for s in severities]


def condition_name(name: str, severity: int) -> str:
    return "clean" if name == "clean" else f"{name}_s{severity}"
