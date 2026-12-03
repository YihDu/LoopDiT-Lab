# LoopDiT-Lab Infra Status (P0–P3 Code & CPU Verification)

Date: 2026-12-03 (CST)  
Repo: `/home/jovyan/projects/loopdit/new/LoopDiT-Lab` (`https://github.com/YihDu/LoopDiT-Lab`)  
Branch: `main` (clean history; core SiT/sampler components adapted from `sihyun-yu/REPA@67f714503e3892f993844aab088ffc5791c92613`)

## Implemented & Verified on CPU

- **P0 Asset Audit & Manifest** (`scripts/audit_assets.py`, `docs/ASSETS.json`, `loopdit/data/manifest.py`, `loopdit/data/latent_dataset.py`):
  - Verified `/data/dyh/loopdit/datasets/imagenet1k_train/latents` (1,281,167 samples, 5 shards, `[4, 32, 32]`, `bfloat16`, scaled `sd-vae-ft-ema` posterior mode × `0.18215`).
  - Verified `val-1024` and `cal-2048` disjointness (`val_cal_overlap_count = 0`).
  - Verified local VAE `/data/dyh/loopdit/models/stabilityai--sd-vae-ft-ema` (`weights_sha256: 32db726da04f06c1...`).
  - Implemented strict `sampled_latent`, `posterior_mean_std`, and `posterior_mean_logvar` readers with shape/scale guards.
- **P0 REPA Fixes** (`models/sit.py`, `samplers.py`, `train.py`):
  - True teacher-free path (no projectors, no RGB I/O, no extra init RNG).
  - Fixed `SiT-S` `decoder_hidden_size=384`.
  - Fixed `grad_accum` step boundary, `unwrap_model` atomic checkpointing + `COMPLETED` marker, DDP-synced EMA with explicit buffer policy, `class_dropout_prob` single-drop mask, and removed hard-coded `num_classes=1000`.
- **P1/P2 Core Engine** (`loopdit/models/`, `loopdit/objectives/`, `loopdit/training/`, `loopdit/diagnostics/`):
  - `LoopedSiT` (dense & sandwich P/C/Q with true `Parameter` sharing), `LoopPlan` (separating `num_rounds`, `round_index`, `depth_coordinate`, `step_size`, `residual_alpha`, `scale_scope`, `planned_budget_dependency`).
  - Explicit `full_rollout(K)` vs `prefix_of(planned_K, exit_k)` guardrails.
  - `repa_sit_linear_v1` linear FM velocity objective (`terminal` & `prefix_full_target` with `sum_to_one`/`sum`).
  - `CostLedger` (FLOPs = 2×MAC, separating estimated vs measured, readout/CFG/teacher/recompute).
  - Deterministic per-`sample_id` generation (Euler ODE, Heun ODE, Euler-Maruyama SDE) invariant to sharding.
- **P3 Config Schema, Registry, Probes & Eval/Budget Tooling** (`loopdit/config.py`, `loopdit/evaluation/`, `scripts/compile_experiments.py`, `scripts/benchmark_throughput.py`, `scripts/estimate_budget.py`, `generate.py`):
  - Compiled all 6 initial configs (`BASE-D12`, `BASE-D8`, `LOOP-U2`, `LOOP-S2`, `LOOP-VR`, `LOOP-VH`) into `configs/compiled/` and `docs/EXPERIMENT_REGISTRY.jsonl` with independent `eval_config_hash` per `inference_scale_policy`.
  - Paired denoising probe with noise-bin breakdown (`loopdit/evaluation/probes.py`).
  - Implemented SD-VAE-ft-EMA latent decoding (`decode_latents_to_uint8`), ADM-format `.npz` export (`save_samples_npz`), k-NN manifold Precision/Recall, and pinned ADM evaluator integration (`openai/guided-diffusion@22e0df8183507e13a7813f8d38d51b072ca1e67c` saved to `/data/dyh/loopdit/eval/adm_evaluator.py`, SHA256 `c8f10ab1406c45d1...`).
  - Added GPU throughput benchmarker (`scripts/benchmark_throughput.py` → `docs/THROUGHPUT.csv`) and training vs. evaluation GPU-hours budget estimator (`scripts/estimate_budget.py`), verified on CPU smoke.

## Pending / Placeholders (No GPU Execution Yet)

- **GPU Functional Smoke & Throughput (`docs/THROUGHPUT.csv`)**: Script ready (`scripts/benchmark_throughput.py`), awaiting GPU execution.
- **GPU-Hours Budget Table**: Script ready (`scripts/estimate_budget.py`), awaiting measured `docs/THROUGHPUT.csv`.
- **ADM Reference Stats (`VIRTUAL_imagenet256_labeled.npz`)**: Downloading to `/data/dyh/loopdit/eval/VIRTUAL_imagenet256_labeled.npz`; once complete, run `scripts/audit_assets.py` + `scripts/compile_experiments.py` to pin `metrics.reference_stats` and `reference_stats_sha256`.
- **P4 Mechanisms** (deferred to P4): Dropless PyTorch MoE (`models/moe.py`), input reinjection / history (`models/conditioning.py`), progressive/alignment losses (`objectives/alignment.py`).
- **P5 External Validation** (deferred to P5): B-scale confirmation, `adapters/dylomo_ddpm.py`, T2I transfer.

## Ready-to-Run Commands

### 1. Train (example: `LOOP-S2`, replace `--device cpu` with `cuda` and adjust batch/steps for GPU)
```bash
PYTHONPATH=. python train.py \
  --config configs/compiled/LOOP-S2.train.yaml \
  --output-dir /data/dyh/loopdit/principles/smoke_LOOP-S2 \
  --max-steps 10 --per-device-batch-size 4 --grad-accumulation-steps 64 \
  --save-every 5 --device cuda
```

### 2. Resume from completed checkpoint
```bash
PYTHONPATH=. python train.py \
  --config configs/compiled/LOOP-S2.train.yaml \
  --output-dir /data/dyh/loopdit/principles/smoke_LOOP-S2 \
  --resume /data/dyh/loopdit/principles/smoke_LOOP-S2/ckpt_step_0000005 \
  --max-steps 10 --per-device-batch-size 4 --grad-accumulation-steps 64 \
  --save-every 5 --device cuda
```

### 3. Standalone Evaluation (independent eval policy + optional VAE decode & ADM NPZ export)
```bash
PYTHONPATH=. python generate.py \
  --config configs/compiled/LOOP-S2.eval.inv_total_rounds.yaml \
  --checkpoint /data/dyh/loopdit/principles/smoke_LOOP-S2/ckpt_step_0000010 \
  --output-dir /data/dyh/loopdit/principles/eval_LOOP-S2_invR \
  --num-samples 64 --batch-size 16 --device cuda --decode-vae --save-npz
```

### 4. GPU Throughput Benchmark & Budget Estimation
```bash
PYTHONPATH=. python scripts/benchmark_throughput.py \
  --device cuda --precision bf16 --world-size 1 \
  --per-device-batch-size 32 --train-steps 10 --warmup-steps 2 \
  --gen-samples 16 --gen-batch-size 16 --output docs/THROUGHPUT.csv

PYTHONPATH=. python scripts/estimate_budget.py \
  --throughput-csv docs/THROUGHPUT.csv \
  --registry-jsonl docs/EXPERIMENT_REGISTRY.jsonl \
  --train-steps 100000
```
