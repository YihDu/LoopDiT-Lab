<div align="center">

# LoopDiT-Lab

**Open Research Codebase for Looped Diffusion Transformers &amp; Multimodal Recurrent Compute**

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/downloads/)
[![PyTorch 2.x](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-black.svg)](LICENSE)

</div>

---

## What We Study

**LoopDiT-Lab** investigates **looped / recurrent computation in Diffusion Transformers** and its extension toward **multimodal generative modeling**.

Starting from a controlled ImageNet-256 latent flow-matching setting, we focus on four concrete questions:

1. **Iso-Compute:** At equal training FLOPs, can a parameter-shared looped model (`Prelude → Shared Core × K → Coda`) match or outperform a deeper dense baseline?
2. **Iso-Parameter:** At equal parameter count, how much quality does extra recurrent depth buy relative to its compute cost?
3. **Test-Time Extrapolation:** How do training depth distributions and residual scaling rules govern performance when extrapolating to deeper inference loops ($K = 1 \dots 8$)?
4. **Stage Dynamics &amp; Multimodal Transfer:** Where along the noise schedule does looping help most, and how do these findings transfer to sparse capacity (MoE) and multimodal architectures (e.g., T2I / MoT)?

---

## Design Principles

- **Hypothesis-neutral:** Loop scaling, depth distribution, and capacity mechanisms are explicit, orthogonal switches rather than baked-in assumptions.
- **Unified backbone:** Dense and looped variants share one clean implementation (`LoopedSiT` + `LoopPlan`); disabling any extension reproduces the baseline numerically.
- **Fair comparisons:** Training and inference budgets are matched before running comparisons, and evaluation policies stay decoupled from training checkpoints.

---

## Quick Start

```bash
# Run CPU parity & unit tests
CUDA_VISIBLE_DEVICES="" PYTHONPATH=. pytest -q tests/

# Compare analytical budgets between two arms (e.g., BASE-D12 vs LOOP-S2)
PYTHONPATH=. python scripts/compare_configs.py \
  configs/compiled/BASE-D12.train.yaml \
  configs/compiled/LOOP-S2.train.yaml

# Train / evaluate
PYTHONPATH=. python train.py --config configs/compiled/LOOP-S2.train.yaml --output-dir outputs/LOOP-S2 --device cuda
PYTHONPATH=. python generate.py --config configs/compiled/LOOP-S2.eval.inv_total_rounds.yaml --checkpoint outputs/LOOP-S2/ckpt_step_0001000 --output-dir outputs/eval --device cuda
```

---

## Contributing

Contributions on looped diffusion, test-time compute scaling, sparse capacity, and multimodal recurrent architectures are welcome. Please keep new mechanisms orthogonal, verify neutrality when disabled with a CPU test, and check [`AGENTS.md`](AGENTS.md) for repository conventions.

## Acknowledgements

- Core SiT backbone and ODE/SDE sampler components are adapted from [REPA](https://github.com/sihyun-yu/REPA) (`67f71450`, MIT License), which builds upon [SiT](https://github.com/willisma/SiT).
- Budget comparison and lineage conventions take inspiration from [LoopTitan](https://github.com/datamllab/LoopTitan) (MIT License).
- Additional references are listed in [`docs/UPSTREAMS.lock.json`](docs/UPSTREAMS.lock.json).

## License

[MIT License](LICENSE)
