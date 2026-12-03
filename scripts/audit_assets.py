#!/usr/bin/env python3
"""P0 read-only CPU asset audit for LoopDiT-Lab.

Verifies train latent shards, val/cal splits, VAE directory, and optional legacy
checkpoints on disk without touching GPUs or modifying existing assets.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
from safetensors import safe_open


def sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def inspect_safetensors_latents(path: Path, sample_check: int = 64) -> dict[str, Any]:
    with safe_open(str(path), framework="pt", device="cpu") as f:
        keys = sorted(f.keys())
        meta = f.metadata() or {}
        tensors: dict[str, Any] = {}
        for k in keys:
            sl = f.get_slice(k)
            shape = list(sl.get_shape())
            n = min(sample_check, shape[0]) if shape else 0
            sample = sl[:n] if n > 0 else f.get_tensor(k)
            info: dict[str, Any] = {
                "shape": shape,
                "dtype": str(sample.dtype),
            }
            if sample.is_floating_point():
                sf = sample.float()
                info["all_finite_sample"] = bool(torch.isfinite(sf).all().item())
                info["sample_mean"] = float(sf.mean().item())
                info["sample_std"] = float(sf.std().item())
                info["sample_min"] = float(sf.min().item())
                info["sample_max"] = float(sf.max().item())
            else:
                info["sample_min"] = int(sample.min().item())
                info["sample_max"] = int(sample.max().item())
            tensors[k] = info
    return {"keys": keys, "metadata": meta, "tensors": tensors}


def load_jsonl_ids(path: Path) -> tuple[list[dict[str, Any]], set[int]]:
    rows: list[dict[str, Any]] = []
    val_row_ids: set[int] = set()
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            rows.append(row)
            if "val_row_idx" in row:
                val_row_ids.add(int(row["val_row_idx"]))
    return rows, val_row_ids


def audit_assets(asset_root: Path, compute_full_sha: bool = False) -> dict[str, Any]:
    datasets_root = asset_root / "datasets"
    models_root = asset_root / "models"

    # 1. Train shards
    train_latents_dir = datasets_root / "imagenet1k_train" / "latents"
    shard_files = sorted(train_latents_dir.glob("train_shard_*_bf16.safetensors"))
    shards_info: list[dict[str, Any]] = []
    total_train = 0
    for idx, sf in enumerate(shard_files):
        sidecar = sf.with_suffix(".json")
        sidecar_data = json.loads(sidecar.read_text(encoding="utf-8")) if sidecar.exists() else {}
        st_info = inspect_safetensors_latents(sf)
        n_rows = int(st_info["tensors"]["latents"]["shape"][0])
        entry: dict[str, Any] = {
            "shard_index": idx,
            "path": str(sf),
            "size_bytes": sf.stat().st_size,
            "num_samples": n_rows,
            "global_offset": total_train,
            "sample_id_prefix": f"imagenet-train-shard{idx}",
            "sidecar": sidecar_data,
            "safetensors": st_info,
        }
        if compute_full_sha:
            entry["sha256"] = sha256_file(sf)
        shards_info.append(entry)
        total_train += n_rows

    # 2. Val-1024 and Cal-2048
    val_dir = datasets_root / "imagenet1k_val" / "v1_seed42_n1024"
    cal_dir = datasets_root / "imagenet1k_cal_disjoint" / "v1_seed100_n2048"

    val_manifest_path = val_dir / "meta" / "manifest.jsonl"
    cal_manifest_path = cal_dir / "meta" / "manifest.jsonl"
    val_rows, val_ids = load_jsonl_ids(val_manifest_path) if val_manifest_path.exists() else ([], set())
    cal_rows, cal_ids = load_jsonl_ids(cal_manifest_path) if cal_manifest_path.exists() else ([], set())
    val_cal_overlap = sorted(val_ids.intersection(cal_ids))

    val_latent_file = val_dir / "latents" / "sd_vae_ft_ema_mode.safetensors"
    cal_latent_file = cal_dir / "latents" / "sd_vae_ft_ema_mode.safetensors"

    # 3. VAE directory
    vae_dir = models_root / "stabilityai--sd-vae-ft-ema"
    vae_config_path = vae_dir / "config.json"
    vae_weights_path = vae_dir / "diffusion_pytorch_model.safetensors"
    vae_info: dict[str, Any] = {
        "local_path": str(vae_dir),
        "exists": vae_dir.exists(),
        "repo_id": "stabilityai/sd-vae-ft-ema",
        "config": json.loads(vae_config_path.read_text(encoding="utf-8")) if vae_config_path.exists() else None,
        "weights_size_bytes": vae_weights_path.stat().st_size if vae_weights_path.exists() else None,
        "weights_sha256": sha256_file(vae_weights_path) if vae_weights_path.exists() else None,
    }

    # 4. Legacy DyLoMo checkpoints (read-only inventory)
    dylomo_dir = models_root / "OneCreamBox--DyLoMo-DiT-ImageNet256"
    dylomo_files = sorted(str(p.relative_to(dylomo_dir)) for p in dylomo_dir.glob("*") if p.is_file()) if dylomo_dir.exists() else []

    # 4b. ADM Reference Stats & Evaluator
    eval_dir = asset_root / "eval"
    adm_ref_path = eval_dir / "VIRTUAL_imagenet256_labeled.npz"
    adm_eval_path = eval_dir / "adm_evaluator.py"

    adm_ref_info: dict[str, Any] = {
        "local_path": str(adm_ref_path),
        "exists": adm_ref_path.exists(),
        "size_bytes": adm_ref_path.stat().st_size if adm_ref_path.exists() else None,
        "sha256": sha256_file(adm_ref_path) if adm_ref_path.exists() else None,
        "keys": None,
    }
    if adm_ref_path.exists():
        with np.load(adm_ref_path, mmap_mode="r") as npz:
            adm_ref_info["keys"] = {k: {"shape": list(npz[k].shape), "dtype": str(npz[k].dtype)} for k in sorted(npz.files)}

    adm_eval_info: dict[str, Any] = {
        "local_path": str(adm_eval_path),
        "exists": adm_eval_path.exists(),
        "upstream_repo": "openai/guided-diffusion",
        "pinned_commit": "22e0df8183507e13a7813f8d38d51b072ca1e67c",
        "sha256": sha256_file(adm_eval_path) if adm_eval_path.exists() else None,
    }

    unresolved_items: list[str] = []
    if not adm_ref_info["exists"]:
        unresolved_items.append("ADM reference stats npz path and sha256 (required before FID-5K/50K)")
    if not adm_eval_info["exists"]:
        unresolved_items.append("ADM evaluator pinned revision/path")

    # 5. Environment summary
    env_info = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda_available_in_audit": torch.cuda.is_available(),
    }

    report: dict[str, Any] = {
        "schema_version": "loopdit_assets_v1",
        "audit_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "audit_mode": "cpu_disk_readonly",
        "asset_root": str(asset_root),
        "environment": env_info,
        "data_protocol": {
            "dataset": "imagenet1k",
            "resolution": 256,
            "cache_kind": "sampled_latent",
            "cache_encoding_detail": "sd_vae_ft_ema_posterior_mode_scaled_bf16",
            "stored_shape": [4, 32, 32],
            "latent_shape": [4, 32, 32],
            "moments_layout": None,
            "cache_is_scaled": True,
            "latent_scale": 0.18215,
            "crop_version": "adm_center_crop_arr_256",
            "augmentation": "canonical",
            "vae_repo": "stabilityai/sd-vae-ft-ema",
            "vae_revision": vae_info["weights_sha256"][:16] if vae_info["weights_sha256"] else "unresolved",
            "vae_local_path": str(vae_dir),
            "note": (
                "Existing 5-shard train cache stores 4-channel posterior mode * 0.18215 in bfloat16 "
                "(keys: latents, class_idx). Do NOT feed to REPA 8-channel moments sampler and do NOT multiply by 0.18215 again."
            ),
        },
        "splits": {
            "train": {
                "num_shards": len(shards_info),
                "num_samples": total_train,
                "shards": shards_info,
            },
            "val": {
                "dir": str(val_dir),
                "manifest_path": str(val_manifest_path),
                "num_manifest_rows": len(val_rows),
                "unique_val_row_ids": len(val_ids),
                "latent_file": str(val_latent_file),
                "latent_info": inspect_safetensors_latents(val_latent_file) if val_latent_file.exists() else None,
            },
            "cal": {
                "dir": str(cal_dir),
                "manifest_path": str(cal_manifest_path),
                "num_manifest_rows": len(cal_rows),
                "unique_val_row_ids": len(cal_ids),
                "latent_file": str(cal_latent_file),
                "latent_info": inspect_safetensors_latents(cal_latent_file) if cal_latent_file.exists() else None,
            },
            "val_cal_overlap_count": len(val_cal_overlap),
            "val_cal_disjoint": len(val_cal_overlap) == 0,
        },
        "vae": vae_info,
        "adm_evaluation": {
            "reference_stats": adm_ref_info,
            "evaluator": adm_eval_info,
        },
        "legacy_models": {
            "dylomo_imagenet256_dir": str(dylomo_dir),
            "files": dylomo_files,
        },
        "unresolved_items": unresolved_items,
    }
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit LoopDiT-Lab data & model assets on CPU.")
    parser.add_argument("--asset-root", type=Path, default=Path("/data/dyh/loopdit"))
    parser.add_argument("--output", type=Path, default=Path("docs/ASSETS.json"))
    parser.add_argument("--full-sha", action="store_true", help="Compute full SHA256 for large train shard files.")
    args = parser.parse_args()

    report = audit_assets(args.asset_root, compute_full_sha=args.full_sha)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {args.output}")
    print(f"  train samples: {report['splits']['train']['num_samples']} across {report['splits']['train']['num_shards']} shards")
    print(f"  val samples:   {report['splits']['val']['num_manifest_rows']}")
    print(f"  cal samples:   {report['splits']['cal']['num_manifest_rows']} (disjoint={report['splits']['val_cal_disjoint']})")
    print(f"  vae sha256:    {report['vae']['weights_sha256']}")


if __name__ == "__main__":
    main()
