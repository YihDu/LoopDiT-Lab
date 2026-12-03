<div align="center">

# LoopDiT-Lab

**Principled Open Research Infrastructure for Looped Diffusion Transformers &amp; Multimodal Recurrent Compute**

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/downloads/)
[![PyTorch 2.x](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-black.svg)](LICENSE)

[Core Principles](#core-principles) · [Research Scope](#research-scope) · [Quick Start](#quick-start) · [Contributing](#contributing) · [Acknowledgements](#acknowledgements)

</div>

---

## Overview

**LoopDiT-Lab** is an open research codebase for studying **looped / recurrent computation in Diffusion Transformers** and extending parameter-shared iterative compute toward **multimodal generative modeling**.

The central question is simple: **under matched budgets, what does looping computation actually buy—and how does it interact with state, capacity, supervision, and generation stages?**

---

## Core Principles

- **Hypothesis-neutral by construction.** Do not bake unverified claims (e.g., whether $1/R$ scaling helps, whether extra rounds monotonically improve denoising, or how routing behaves across depth) into framework defaults. Every mechanism is an explicit, testable switch.
- **One readable backbone, orthogonal extensions.** Keep dense and looped variants inside a single unified architecture (`LoopedSiT` + `LoopPlan`) rather than forking model files. Any new mechanism must be **bit-for-bit neutral when disabled**.
- **Budget contracts before compute.** Verify analytical parity (parameters, training FLOPs, and inference FLOPs across NFE and CFG) on CPU before launching comparative runs. Resource matching is a precondition for fair comparison, never a substitute for empirical quality.
- **Immutable evaluators &amp; lossless records.** Separate training configs from inference scaling policies, lock deterministic per-sample evaluation and quantization rules, guard evaluator paths against accidental drift, and keep every study—including negative and failed runs—versioned inside [`docs/studies/`](docs/studies/).

---

## Research Scope

- **Controlled Starting Setting:** Latent flow matching on ImageNet-256 (`repa_sit_linear_v1`) with iso-compute, iso-parameter, and variable-depth / residual-scaling reference arms.
- **Test-Time Compute &amp; Dynamics:** Independent full-rollout depth extrapolation ($K$-scaling) paired with noise-bin denoising probes and deterministic ODE/SDE generation.
- **Toward Multimodal Recurrent Generation:** Clean extension hooks for per-visit specialization, state reinjection, sparse MoE capacity, and transfer to text-to-image and unified multimodal diffusion backbones.

---

## Quick Start

```bash
# 1. Verify numerical parity, gradients, resume & governance on CPU
CUDA_VISIBLE_DEVICES="" PYTHONPATH=. pytest -q tests/

# 2. Inspect experiment lineage & run pre-flight budget comparison
PYTHONPATH=. python scripts/lineage.py
PYTHONPATH=. python scripts/compare_configs.py \
  configs/compiled/BASE-D12.train.yaml \
  configs/compiled/LOOP-S2.train.yaml

# 3. Export & preview the static research telemetry dashboard
PYTHONPATH=. python scripts/export_site_data.py
python scripts/serve_site.py --port 8080
```

For full training, exact resume, standalone evaluation, and private dashboard deployment commands, see [`docs/INFRA_STATUS.md`](docs/INFRA_STATUS.md) and [`docs/CLOUDFLARE_DEPLOY.md`](docs/CLOUDFLARE_DEPLOY.md).

---

## Contributing

Contributions from both human researchers and coding agents are welcome. Please read [`AGENTS.md`](AGENTS.md) before making changes:

1. Add new mechanisms as orthogonal config fields with a CPU parity test proving neutrality when disabled.
2. Do not modify protected evaluator, sampler, or baseline protocol files during routine experiment iterations.
3. Run `pytest`, `scripts/compile_experiments.py`, and `scripts/guard.py` prior to opening a PR.

---

## Acknowledgements

- **Adapted from [REPA](https://github.com/sihyun-yu/REPA)** (`sihyun-yu/REPA@67f71450`, MIT License), building upon [SiT](https://github.com/willisma/SiT), for core backbone and ODE/SDE sampler components.
- **Inspired by [LoopTitan](https://github.com/datamllab/LoopTitan)** (MIT License) for pre-flight CPU budget contracts, experiment lineage, and agent governance.
- Upstream commits and methodological references are pinned in [`docs/UPSTREAMS.lock.json`](docs/UPSTREAMS.lock.json).

## License

Released under the [MIT License](LICENSE).
