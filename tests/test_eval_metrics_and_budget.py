"""CPU tests for VAE decode, ADM NPZ export, FID/PR math, throughput CSV, and budget estimation."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn

from loopdit.evaluation.metrics import (
    compute_frechet_distance,
    compute_precision_recall,
    decode_latents_to_uint8,
    evaluate_generation_placeholder,
    load_adm_reference_stats,
    parse_adm_evaluator_stdout,
    save_samples_npz,
    sha256_file,
)
from scripts.benchmark_throughput import benchmark_single_config, write_throughput_csv
from scripts.estimate_budget import (
    estimate_budgets,
    load_registry_jsonl,
    load_throughput_csv,
    render_markdown_table,
)


class _StubVAE(nn.Module):
    """Deterministic lightweight VAE stub that verifies latent_scale division."""

    def decode(self, z: torch.Tensor) -> SimpleNamespace:
        # Map [B, 4, H, W] -> [B, 3, H, W] clamped to [-1, 1]
        return SimpleNamespace(sample=torch.tanh(z[:, :3]))


def test_decode_latents_and_save_adm_npz(tmp_path: Path) -> None:
    latents = torch.zeros((4, 4, 8, 8), dtype=torch.float32)
    labels = torch.tensor([1, 2, 3, 4], dtype=torch.long)
    imgs = decode_latents_to_uint8(
        latents,
        vae=_StubVAE(),
        latent_scale=0.18215,
        batch_size=2,
        device="cpu",
    )
    assert imgs.shape == (4, 8, 8, 3)
    assert imgs.dtype == np.uint8
    # tanh(0) = 0 -> 127.5 -> uint8(127)
    assert int(imgs[0, 0, 0, 0]) == 127

    npz_path = save_samples_npz(imgs, labels, tmp_path / "samples.npz")
    assert npz_path.exists()
    with np.load(npz_path) as data:
        assert "arr_0" in data.files
        assert "labels" in data.files
        assert data["arr_0"].shape == (4, 8, 8, 3)
        assert data["arr_0"].dtype == np.uint8
        assert np.array_equal(data["labels"], np.array([1, 2, 3, 4], dtype=np.int64))


def test_fid_and_precision_recall_math() -> None:
    rng = np.random.default_rng(42)
    ref = rng.normal(loc=0.0, scale=1.0, size=(64, 16))
    gen_same = rng.normal(loc=0.0, scale=1.0, size=(64, 16))
    gen_far = rng.normal(loc=50.0, scale=1.0, size=(64, 16))

    mu = np.zeros(16)
    cov = np.eye(16)
    assert abs(compute_frechet_distance(mu, cov, mu, cov)) < 1e-10
    assert abs(compute_frechet_distance(mu, cov, mu + 1.0, cov) - 16.0) < 1e-8

    p_same, r_same = compute_precision_recall(ref, gen_same, k=3)
    p_far, r_far = compute_precision_recall(ref, gen_far, k=3)
    assert p_same > 0.5 and r_same > 0.5
    assert p_far == 0.0 and r_far == 0.0


def test_adm_stdout_parser_and_reference_stats_loader(tmp_path: Path) -> None:
    sample_stdout = (
        "computing reference batch activations...\n"
        "Inception Score: 245.12\n"
        "FID: 2.345\n"
        "sFID: 4.567\n"
        "Precision: 0.812\n"
        "Recall: 0.623\n"
    )
    parsed = parse_adm_evaluator_stdout(sample_stdout)
    assert parsed["inception_score"] == 245.12
    assert parsed["fid"] == 2.345
    assert parsed["sfid"] == 4.567
    assert parsed["precision"] == 0.812
    assert parsed["recall"] == 0.623

    ref_npz = tmp_path / "ref.npz"
    np.savez(ref_npz, mu=np.zeros(4), sigma=np.eye(4), mu_s=np.zeros(4), sigma_s=np.eye(4))
    sha = sha256_file(ref_npz)
    loaded = load_adm_reference_stats(ref_npz, expected_sha256=sha[:16])
    assert loaded["mu"].shape == (4,)
    assert loaded["sigma"].shape == (4, 4)

    status = evaluate_generation_placeholder(
        reference_stats=str(ref_npz),
        evaluator_revision="openai/guided-diffusion@22e0df81",
        num_generated=64,
        sample_npz=tmp_path / "gen.npz",
        evaluator_script="/data/dyh/loopdit/eval/adm_evaluator.py",
    )
    assert status["status"] == "ready_for_adm_evaluator"
    assert "adm_command" in status
    assert str(ref_npz) in status["adm_command"]


def test_throughput_csv_and_budget_estimator_cpu_smoke(tmp_path: Path) -> None:
    row = benchmark_single_config(
        "BASE-D8",
        Path("configs/compiled/BASE-D8.train.yaml"),
        device_str="cpu",
        precision="fp32",
        world_size=1,
        per_device_batch_size=1,
        grad_accum_override=1,
        warmup_steps=0,
        train_steps=1,
        gen_samples=1,
        gen_batch_size=1,
        gen_steps_override=1,
    )
    csv_path = tmp_path / "THROUGHPUT.csv"
    write_throughput_csv([row], csv_path)
    loaded_rows = load_throughput_csv(csv_path)
    assert len(loaded_rows) == 1
    assert loaded_rows[0]["config_id"] == "BASE-D8"

    reg = load_registry_jsonl(Path("docs/EXPERIMENT_REGISTRY.jsonl"))
    est = estimate_budgets(
        loaded_rows,
        reg,
        train_steps=1000,
        num_eval_checkpoints=2,
        exploratory_samples=64,
        confirmatory_samples=128,
        eval_seeds=1,
    )
    assert len(est) == 1
    assert est[0]["train_gpu_hours"] > 0.0
    assert est[0]["exploratory_eval_gpu_hours"] > 0.0
    assert est[0]["confirmatory_eval_gpu_hours"] > 0.0
    md = render_markdown_table(est)
    assert "`BASE-D8`" in md
    assert "**Total**" in md
