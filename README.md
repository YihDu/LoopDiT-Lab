<div align="center">

# LoopDiT-Lab

**Principled Open Research Infrastructure for Looped Diffusion Transformers &amp; Multimodal Recurrent Compute**

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/downloads/)
[![PyTorch 2.x](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![CPU Gates: 29/29](https://img.shields.io/badge/CPU%20Equivalence%20Gates-29%2F29%20PASS-047857)](docs/BASELINE_EQUIVALENCE.md)
[![Protocol: repa_sit_linear_v1](https://img.shields.io/badge/Protocol-repa__sit__linear__v1-1D4ED8)](configs/base_setting.yaml)
[![License: MIT](https://img.shields.io/badge/License-MIT-black.svg)](LICENSE)

[At a Glance](#at-a-glance) · [Design Space &amp; Roadmap](#design-space--roadmap) · [Experiment Matrix](#initial-experiment-matrix) · [Quick Start](#quick-start) · [Contributing &amp; Agents](#contributing-humans--coding-agents) · [Telemetry Dashboard](#telemetry-dashboard)

</div>

---

## At a Glance

**LoopDiT-Lab** is an open, reproducible research codebase for systematically studying **looped / recurrent computation in Diffusion Transformers (DiT / SiT)** and extending parameter-shared iterative compute toward **multimodal generative modeling** (class-conditional image generation, text-to-image, and unified multimodal backbones).

Rather than baking in unverified assumptions (e.g., whether $1/R$ scaling helps, whether extra rounds monotonically improve denoising, or how MoE capacity interacts with parameter reuse), LoopDiT-Lab isolates every design axis into a clean, auditable, budget-matched research setting:

| Pillar | What It Guarantees | Entrypoint |
| :--- | :--- | :--- |
| **One Readable Backbone** | Unified dense &amp; sandwich (`Prelude → Shared Core × K → Coda`) `LoopedSiT` with explicit `LoopPlan` separation (`num_rounds`, `residual_alpha`, `scale_scope`, `full_rollout` vs. `prefix_of`). | [`loopdit/models/looped_sit.py`](loopdit/models/looped_sit.py) |
| **Pre-Flight Budget Contracts** | Compare any two configs on CPU **before** spending GPU hours: verifies `unique_params`, `train_flops_per_update`, and `gen_flops_per_sample (@ NFE×CFG)` within `±5%` plus effective config diff. | [`scripts/compare_configs.py`](scripts/compare_configs.py) |
| **Bit-for-Bit Verified Parity** | 29 CPU tests covering Dense/$R=1$ parity ($\alpha=1$ and $\alpha=0.5$), shared-core gradient summation, prefix guardrails, exact `grad_accum` resume, 2-rank DDP sync, and shard-invariant ODE/SDE sampling. | [`docs/BASELINE_EQUIVALENCE.md`](docs/BASELINE_EQUIVALENCE.md) |
| **Repo-Native Study Ledger** | Every study pre-registers its arms, controls, and decision rules under `docs/studies/`; failed and negative runs stay permanently recorded. Protected evaluators are guarded against accidental edits. | [`AGENTS.md`](AGENTS.md) · [`docs/studies/`](docs/studies/) |

---

## Design Space &amp; Roadmap

LoopDiT-Lab starts from a tightly controlled **ImageNet-256 latent flow-matching baseline (`repa_sit_linear_v1`)** and is structured so researchers and coding agents can cleanly contribute orthogonal mechanisms and multimodal extensions via PR:

| Axis | Mechanism / Extension | Status | Code Location / Contribution Target |
| :--- | :--- | :---: | :--- |
| **Core Topology** | Dense SiT &amp; parameter-shared Sandwich (`P / C×K / Q`) | ✅ Verified | `loopdit/models/looped_sit.py` |
| **Loop Semantics** | `LoopPlan`, `sublayer` vs. `whole_core` scaling, `full_rollout` vs. `prefix_of` | ✅ Verified | `loopdit/models/loop_plan.py` |
| **Supervision** | Linear FM velocity (`terminal` &amp; `prefix_full_target`, `sum_to_one` / `sum`) | ✅ Verified | `loopdit/objectives/flow.py`, `prefix.py` |
| **Evaluation &amp; Probes** | Deterministic per-`sample_id` ODE/SDE, noise-bin paired probe, SD-VAE decode, pinned ADM NPZ/evaluator | ✅ Verified | `samplers.py`, `loopdit/evaluation/` |
| **Budget &amp; Governance** | Pre-flight CPU budget comparator, lineage tree, `CostLedger`, `THROUGHPUT.csv` &amp; GPU-h estimator, protected-path guard | ✅ Verified | `scripts/compare_configs.py`, `lineage.py`, `guard.py` |
| **Loop Specialization (P4)** | Per-visit attention/norm/router, `visit_residual_scales`, per-visit LoRA, `output_lr_scale` / `output_init_scale` under adaLN-Zero | 🧩 Open for PR | `loopdit/models/` |
| **State &amp; Capacity (P4)** | Input reinjection (`add` / `linear` / `diag_decay`), dropless PyTorch MoE, progressive &amp; alignment losses | 🧩 Open for PR | `loopdit/models/`, `loopdit/objectives/` |
| **Multimodal &amp; T2I (P5)** | Text-to-Image (MMDiT / cross-attention) transfer, unified multimodal looped diffusion, B/XL scaling &amp; external adapters | 🧩 Open for PR | `loopdit/models/`, `configs/` |

---

## Initial Experiment Matrix

Compiled from [`configs/base_setting.yaml`](configs/base_setting.yaml) + [`configs/initial_experiments.yaml`](configs/initial_experiments.yaml) into [`configs/compiled/`](configs/compiled/) and [`docs/EXPERIMENT_REGISTRY.jsonl`](docs/EXPERIMENT_REGISTRY.jsonl):

```text
BASE-D12 (compute_reference | 32.96M params | exec=12.0 blk)
└── BASE-D8 (parameter_reference | 22.32M params | exec=8.0 blk)
    └── LOOP-U2 (shared_core_reference | 22.32M params | exec=12.0 blk)
        └── LOOP-S2 (native_scaled_reference | 22.32M params | exec=12.0 blk | α=0.5)
            ├── LOOP-VR (variable R∈{1,2,3} | inv_total_rounds)
            └── LOOP-VH (variable R∈{1,2,3} | constant α=0.5)
```

| Arm | Contract Role | Topology | Physical Blocks | Mean Executed | Residual Rule | Train $R$ | Eval Policies |
| :--- | :--- | :--- | :---: | :---: | :--- | :---: | :--- |
| `BASE-D12` | Iso-compute reference | Dense (12) | 12 | 12 | `constant (1.0)` | `{1}` | `native` |
| `BASE-D8` | Iso-parameter reference | Dense (8) | 8 | 8 | `constant (1.0)` | `{1}` | `native` |
| `LOOP-U2` | Unscaled shared core | Sandwich (2/4/2) | 8 | 12 | `constant (1.0)` | `{2}` | `native` |
| `LOOP-S2` | Scaled shared core | Sandwich (2/4/2) | 8 | 12 | `constant (0.5)` | `{2}` | `fixed_0p5`, `inv_total_rounds` |
| `LOOP-VR` | Variable depth ($1/R$) | Sandwich (2/4/2) | 8 | 12 | `inv_total_rounds` | `{1, 2, 3}` | `inv_total_rounds`, `fixed_0p5` |
| `LOOP-VH` | Variable depth ($\alpha=0.5$) | Sandwich (2/4/2) | 8 | 12 | `constant (0.5)` | `{1, 2, 3}` | `fixed_0p5`, `inv_total_rounds` |

---

## Quick Start

### 1. Verify Everything on CPU (No GPU Required)

```bash
# Run all 29 CPU equivalence, gradient, resume, eval & governance tests
CUDA_VISIBLE_DEVICES="" PYTHONPATH=. pytest -q tests/

# Print experiment lineage tree
PYTHONPATH=. python scripts/lineage.py

# Pre-flight budget comparison (example: iso-compute check BASE-D12 vs LOOP-S2)
PYTHONPATH=. python scripts/compare_configs.py \
  configs/compiled/BASE-D12.train.yaml \
  configs/compiled/LOOP-S2.train.yaml
```

### 2. Train, Resume &amp; Evaluate

```bash
# Train an arm (replace batch/accum to satisfy world_size * per_dev * accum == 256)
PYTHONPATH=. python train.py \
  --config configs/compiled/LOOP-S2.train.yaml \
  --output-dir outputs/LOOP-S2 \
  --max-steps 1000 --per-device-batch-size 32 --grad-accumulation-steps 8 \
  --save-every 500 --device cuda

# Exact bit-for-bit resume from a COMPLETED checkpoint
PYTHONPATH=. python train.py \
  --config configs/compiled/LOOP-S2.train.yaml \
  --output-dir outputs/LOOP-S2 \
  --resume outputs/LOOP-S2/ckpt_step_0000500 \
  --max-steps 1000 --per-device-batch-size 32 --grad-accumulation-steps 8 \
  --save-every 500 --device cuda

# Standalone evaluation under an independent inference policy (+ VAE decode & ADM NPZ export)
PYTHONPATH=. python generate.py \
  --config configs/compiled/LOOP-S2.eval.inv_total_rounds.yaml \
  --checkpoint outputs/LOOP-S2/ckpt_step_0001000 \
  --output-dir outputs/eval_LOOP-S2_invR \
  --num-samples 64 --batch-size 16 --device cuda --decode-vae --save-npz
```

### 3. GPU Throughput &amp; Budget Estimation

```bash
PYTHONPATH=. python scripts/benchmark_throughput.py \
  --device cuda --precision bf16 --world-size 1 \
  --per-device-batch-size 32 --train-steps 10 --output docs/THROUGHPUT.csv

PYTHONPATH=. python scripts/estimate_budget.py \
  --throughput-csv docs/THROUGHPUT.csv \
  --registry-jsonl docs/EXPERIMENT_REGISTRY.jsonl \
  --train-steps 100000
```

---

## Telemetry Dashboard

`LoopDiT-Lab` includes a zero-build static research dashboard in [`docs/site/`](docs/site/) driven by [`scripts/export_site_data.py`](scripts/export_site_data.py):

```bash
# Rebuild dashboard bundle from registry, lineage, studies & optional local results
PYTHONPATH=. python scripts/export_site_data.py

# Local preview or instant password-protected public tunnel (no login required)
python scripts/serve_site.py --port 8080 --password "your-passphrase" --tunnel
```

See [`docs/CLOUDFLARE_DEPLOY.md`](docs/CLOUDFLARE_DEPLOY.md) for persistent Cloudflare Pages deployment.

---

## Contributing (Humans &amp; Coding Agents)

We welcome PRs exploring **looped architectures for diffusion, video, and multimodal generation**. If you (or your coding agent) want to contribute:

1. **Read [`AGENTS.md`](AGENTS.md) first** — it defines the research protocol, protected evaluator paths, and approval gates.
2. **Keep new mechanisms orthogonal &amp; neutral when disabled** — add fields to `LoopedSiT` / `LoopPlan` and `configs/base_setting.yaml`, never duplicate the backbone into `sit_v2.py`.
3. **Add a CPU parity test** under `tests/` proving that turning the new mechanism off reproduces the baseline within `1e-6`, and turning it on has exact gradients / shape invariants.
4. **Pre-flight check before opening a PR**:
   ```bash
   CUDA_VISIBLE_DEVICES="" PYTHONPATH=. pytest -q tests/
   PYTHONPATH=. python scripts/compile_experiments.py
   PYTHONPATH=. python scripts/export_site_data.py
   PYTHONPATH=. python scripts/guard.py --base origin/main
   ```

---

## Repository Structure

```text
LoopDiT-Lab/
├── AGENTS.md                   # Research & coding-agent protocol and protected-path rules
├── models/sit.py               # Unified SiT backbone (adapted from REPA/SiT)
├── loopdit/                    # Core library: config, data, models, objectives, training, eval
├── configs/
│   ├── base_setting.yaml       # Locked baseline protocol (repa_sit_linear_v1)
│   ├── initial_experiments.yaml# Lineage, arms & comparison contracts
│   └── compiled/               # Validated train/eval YAMLs with canonical hashes
├── scripts/                    # audit, compile, compare, lineage, guard, benchmark, budget, serve
├── tests/                      # 29 CPU equivalence, gradient, resume, eval & governance tests
├── docs/
│   ├── studies/                # Repo-native study specs & immutable run ledgers
│   ├── site/                   # Zero-build static telemetry dashboard
│   ├── INFRA_STATUS.md         # Current implementation & GPU verification status
│   ├── BASELINE_EQUIVALENCE.md # Verified parity gates
│   └── UPSTREAMS.lock.json     # Pinned upstream commits & references
├── train.py                    # Unified single-GPU / DDP training entrypoint
├── generate.py                 # Standalone deterministic evaluation & NPZ worker
└── samplers.py                 # Euler ODE, Heun ODE, and Euler-Maruyama SDE samplers
```

---

## Acknowledgements

- **Adapted from [REPA](https://github.com/sihyun-yu/REPA)** (`sihyun-yu/REPA@67f71450`, MIT License): core `SiT` backbone (`models/sit.py`) and ODE/SDE sampler formulations (`samplers.py`) were adapted and refactored into the unified `LoopDiT-Lab` engine, which builds upon [SiT](https://github.com/willisma/SiT).
- **Inspired by [LoopTitan](https://github.com/datamllab/LoopTitan)** (MIT License) for pre-flight CPU budget contracts, experiment lineage trees, and protected-path agent governance.
- Additional architectural and methodological references ([LightningDiT](https://github.com/hustvl/LightningDiT), [REG](https://github.com/Martinser/REG), [iREPA](https://github.com/End2End-Diffusion/iREPA), [Looped-DiT](https://github.com/OpenSenseNova/Looped-DiT), [Dooop](https://github.com/WinterCCC/Distill-to-Loop)) are pinned in [`docs/UPSTREAMS.lock.json`](docs/UPSTREAMS.lock.json).

## License

Released under the [MIT License](LICENSE).
