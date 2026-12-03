"""Locked image quantization, VAE decoding, NPZ export, and pinned ADM evaluation hooks."""
from __future__ import annotations

import hashlib
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch
from scipy import linalg


def sha256_file(path: str | Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def quantize_images(images_minus1_to_1: np.ndarray, *, profile: str = "locked_eval_profile") -> np.ndarray:
    """Quantize [-1, 1] float images to uint8 with an explicit, locked rounding rule."""
    if profile == "locked_eval_profile":
        arr = np.clip(127.5 * images_minus1_to_1 + 127.5, 0.0, 255.0)
        return arr.astype(np.uint8)
    raise ValueError(f"Unsupported image_quantization profile: {profile!r}")


@torch.no_grad()
def decode_latents_to_uint8(
    latents: torch.Tensor,
    *,
    vae: Any = None,
    vae_path: Optional[str | Path] = None,
    latent_scale: float = 0.18215,
    batch_size: int = 16,
    device: str | torch.device = "cpu",
    quantization_profile: str = "locked_eval_profile",
) -> np.ndarray:
    """Decode scaled [N, C, H, W] latents via AutoencoderKL into locked [N, H_img, W_img, 3] uint8 images."""
    if vae is None:
        if vae_path is None:
            raise ValueError("Either `vae` or `vae_path` must be provided to decode_latents_to_uint8.")
        from diffusers import AutoencoderKL

        vae = AutoencoderKL.from_pretrained(str(vae_path))
    dev = torch.device(device)
    vae = vae.to(dev)
    vae.eval()

    chunks: list[np.ndarray] = []
    n = int(latents.shape[0])
    scale = float(latent_scale)
    for start in range(0, n, int(batch_size)):
        z = latents[start : start + int(batch_size)].to(device=dev, dtype=torch.float32) / scale
        decoded = vae.decode(z)
        imgs = decoded.sample if hasattr(decoded, "sample") else decoded
        imgs_nhwc = imgs.detach().to(device="cpu", dtype=torch.float32).permute(0, 2, 3, 1).numpy()
        chunks.append(quantize_images(imgs_nhwc, profile=quantization_profile))
    return np.concatenate(chunks, axis=0) if chunks else np.empty((0, 0, 0, 3), dtype=np.uint8)


def save_samples_npz(
    images_uint8: np.ndarray,
    labels: Optional[np.ndarray | torch.Tensor],
    output_path: str | Path,
) -> Path:
    """Save generated images in OpenAI ADM evaluator NPZ convention (`arr_0` uint8 NHWC)."""
    if images_uint8.dtype != np.uint8:
        raise ValueError(f"ADM sample NPZ requires uint8 images, got {images_uint8.dtype}")
    if images_uint8.ndim != 4 or images_uint8.shape[-1] != 3:
        raise ValueError(f"Expected NHWC uint8 images with 3 channels, got shape {images_uint8.shape}")
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, np.ndarray] = {"arr_0": images_uint8}
    if labels is not None:
        if isinstance(labels, torch.Tensor):
            labels_np = labels.detach().cpu().numpy().astype(np.int64)
        else:
            labels_np = np.asarray(labels, dtype=np.int64)
        payload["labels"] = labels_np
    np.savez(out, **payload)
    return out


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
    covmean = linalg.sqrtm(sigma1.dot(sigma2))
    if not np.isfinite(covmean).all():
        offset = np.eye(sigma1.shape[0]) * eps
        covmean = linalg.sqrtm((sigma1 + offset).dot(sigma2 + offset))
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    return float(diff.dot(diff) + np.trace(sigma1) + np.trace(sigma2) - 2.0 * np.trace(covmean))


def _pairwise_sq_dists(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a64 = np.asarray(a, dtype=np.float64)
    b64 = np.asarray(b, dtype=np.float64)
    aa = np.sum(a64 * a64, axis=1, keepdims=True)
    bb = np.sum(b64 * b64, axis=1, keepdims=True).T
    d2 = aa + bb - 2.0 * (a64 @ b64.T)
    return np.maximum(d2, 0.0)


def compute_precision_recall(
    ref_features: np.ndarray,
    gen_features: np.ndarray,
    *,
    k: int = 3,
) -> tuple[float, float]:
    """Kynkaanniemi et al. / OpenAI ADM k-NN manifold precision and recall."""
    ref = np.asarray(ref_features, dtype=np.float64)
    gen = np.asarray(gen_features, dtype=np.float64)
    if ref.ndim != 2 or gen.ndim != 2 or ref.shape[1] != gen.shape[1]:
        raise ValueError(f"Feature shape mismatch: ref={ref.shape}, gen={gen.shape}")
    if ref.shape[0] <= k or gen.shape[0] <= k:
        raise ValueError(f"Need > k={k} samples in both ref ({ref.shape[0]}) and gen ({gen.shape[0]})")

    # Radii of k-th nearest neighbor (excluding self at index 0 after partition)
    d_rr = _pairwise_sq_dists(ref, ref)
    np.fill_diagonal(d_rr, np.inf)
    ref_radii = np.partition(d_rr, k - 1, axis=1)[:, k - 1]

    d_gg = _pairwise_sq_dists(gen, gen)
    np.fill_diagonal(d_gg, np.inf)
    gen_radii = np.partition(d_gg, k - 1, axis=1)[:, k - 1]

    d_rg = _pairwise_sq_dists(ref, gen)  # [N_ref, N_gen]
    precision = float(np.mean(np.any(d_rg <= ref_radii[:, None], axis=0)))
    recall = float(np.mean(np.any(d_rg <= gen_radii[None, :], axis=1)))
    return precision, recall


def load_adm_reference_stats(
    npz_path: str | Path,
    *,
    expected_sha256: Optional[str] = None,
) -> dict[str, Any]:
    """Load precomputed ADM reference statistics (`mu`, `sigma`, `mu_s`, `sigma_s`) from an NPZ."""
    p = Path(npz_path)
    if not p.exists():
        raise FileNotFoundError(f"ADM reference stats file not found: {p}")
    actual_sha = None
    if expected_sha256 and expected_sha256 != "unresolved":
        actual_sha = sha256_file(p)
        if not actual_sha.startswith(expected_sha256):
            raise ValueError(
                f"ADM reference stats SHA256 mismatch for {p}: expected prefix {expected_sha256}, got {actual_sha}"
            )
    with np.load(p) as data:
        keys = sorted(data.files)
        out: dict[str, Any] = {"path": str(p), "keys": keys, "sha256": actual_sha}
        for key in ("mu", "sigma", "mu_s", "sigma_s"):
            if key in data.files:
                out[key] = np.asarray(data[key])
    return out


_ADM_METRIC_PATTERNS = {
    "inception_score": re.compile(r"Inception Score:\s*([0-9eE.+\-]+)"),
    "fid": re.compile(r"(?<!s)FID:\s*([0-9eE.+\-]+)"),
    "sfid": re.compile(r"sFID:\s*([0-9eE.+\-]+)"),
    "precision": re.compile(r"Precision:\s*([0-9eE.+\-]+)"),
    "recall": re.compile(r"Recall:\s*([0-9eE.+\-]+)"),
}


def parse_adm_evaluator_stdout(stdout: str) -> dict[str, Optional[float]]:
    parsed: dict[str, Optional[float]] = {}
    for k, pat in _ADM_METRIC_PATTERNS.items():
        m = pat.search(stdout)
        parsed[k] = float(m.group(1)) if m else None
    return parsed


def run_adm_evaluator_subprocess(
    *,
    reference_stats: str | Path,
    sample_npz: str | Path,
    evaluator_script: str | Path,
    python_executable: str | Path = sys.executable,
    timeout_sec: int = 3600,
) -> dict[str, Any]:
    """Invoke the pinned OpenAI guided-diffusion `evaluator.py` in a subprocess and parse metrics."""
    cmd = [
        str(python_executable),
        str(evaluator_script),
        str(reference_stats),
        str(sample_npz),
    ]
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        timeout=timeout_sec,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"ADM evaluator exited with code {proc.returncode}.\n"
            f"CMD: {' '.join(cmd)}\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    parsed = parse_adm_evaluator_stdout(proc.stdout)
    return {
        "status": "evaluated_adm_pinned",
        "command": cmd,
        **parsed,
    }


def evaluate_generation_placeholder(
    *,
    reference_stats: Optional[str],
    evaluator_revision: Optional[str],
    num_generated: int,
    sample_npz: Optional[str | Path] = None,
    evaluator_script: Optional[str | Path] = None,
    adm_python: Optional[str | Path] = None,
) -> dict[str, Any]:
    """Evaluate generated NPZ with pinned ADM evaluator if configured, or emit explicit provenance status."""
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

    result: dict[str, Any] = {
        "status": "ready_for_adm_evaluator",
        "reference_stats": str(reference_stats),
        "evaluator_revision": str(evaluator_revision),
        "num_generated": int(num_generated),
        "fid": None,
        "sfid": None,
        "precision": None,
        "recall": None,
    }
    if sample_npz is not None:
        result["sample_npz"] = str(sample_npz)
    if evaluator_script is not None and sample_npz is not None:
        py = str(adm_python) if adm_python is not None else "python"
        result["adm_command"] = f"{py} {evaluator_script} {reference_stats} {sample_npz}"
        if adm_python is not None:
            eval_out = run_adm_evaluator_subprocess(
                reference_stats=reference_stats,
                sample_npz=sample_npz,
                evaluator_script=evaluator_script,
                python_executable=adm_python,
            )
            result.update(eval_out)
    return result
