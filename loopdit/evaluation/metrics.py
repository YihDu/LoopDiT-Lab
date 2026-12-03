"""Locked image quantization and pinned ADM FID/sFID/precision/recall evaluation hooks."""
from __future__ import annotations

from typing import Any, Optional

import numpy as np
from scipy import linalg


def quantize_images(images_minus1_to_1: np.ndarray, *, profile: str = "locked_eval_profile") -> np.ndarray:
    """Quantize [-1, 1] float images to uint8 with an explicit, locked rounding rule."""
    if profile == "locked_eval_profile":
        arr = np.clip(127.5 * images_minus1_to_1 + 127.5, 0.0, 255.0)
        return arr.astype(np.uint8)
    raise ValueError(f"Unsupported image_quantization profile: {profile!r}")


def compute_frechet_distance(
    mu1: np.ndarray,
    sigma1: np.ndarray,
    mu2: np.ndarray,
    sigma2: np.ndarray,
    eps: float = 1e-6,
) -> float:
    """Standard Frechet distance between two Gaussians (used by ADM evaluator)."""
    mu1 = np.atleast_1d(mu1).astype(np.float64)
    mu2 = np.atleast_1d(mu2).astype(np.float64)
    sigma1 = np.atleast_2d(sigma1).astype(np.float64)
    sigma2 = np.atleast_2d(sigma2).astype(np.float64)
    diff = mu1 - mu2
    covmean, _ = linalg.sqrtm(sigma1.dot(sigma2), disp=False)
    if not np.isfinite(covmean).all():
        offset = np.eye(sigma1.shape[0]) * eps
        covmean = linalg.sqrtm((sigma1 + offset).dot(sigma2 + offset))
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    return float(diff.dot(diff) + np.trace(sigma1) + np.trace(sigma2) - 2.0 * np.trace(covmean))


def evaluate_generation_placeholder(
    *,
    reference_stats: Optional[str],
    evaluator_revision: Optional[str],
    num_generated: int,
) -> dict[str, Any]:
    """Fail-fast or explicit unresolved status when pinned ADM reference stats are not yet configured."""
    if not reference_stats or reference_stats == "unresolved" or not evaluator_revision or evaluator_revision == "unresolved":
        return {
            "status": "unresolved_reference_stats",
            "num_generated": int(num_generated),
            "fid": None,
            "sfid": None,
            "precision": None,
            "recall": None,
            "note": "Pin metrics.reference_stats, reference_stats_sha256, and evaluator_revision before reporting FID/P/R.",
        }
    return {
        "status": "ready_for_adm_evaluator",
        "reference_stats": reference_stats,
        "evaluator_revision": evaluator_revision,
        "num_generated": int(num_generated),
    }
