<div align="center">

# LoopDiT-Lab

**Open Research Codebase for Looped Diffusion Transformers &amp; Multimodal Recurrent Compute**

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/downloads/)
[![PyTorch 2.x](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-black.svg)](LICENSE)

<br />
<br />

<img src="docs/assets/loopdit_architecture.svg" alt="Looped DiT Dual-Axis Architecture (Timestep × Block Depth) and Shared-Core Block Anatomy" width="100%" />

</div>

---

## What We Study

**LoopDiT-Lab** investigates **looped / recurrent computation in Diffusion Transformers** and its extension toward **multimodal generative modeling**.

Starting from a controlled ImageNet-256 latent flow-matching setting (`configs/experiment_atlas.yaml`), we organize the space top-down from **dual-community fair anchors (`Q0`)** into five orthogonal questions:

1. **Q1 — Topology &amp; Sharing:** Where to loop (`Prelude / Core / Coda`) and what to specialize per visit (`Norm`, `adaLN`, round conditioning)?
2. **Q2 — Recurrent State Dynamics:** How to maintain fixed-point stability and prevent spatial amnesia across visits (step-size scope, adaptive residual damping, anchor reinjection, modern `RoPE + RMSNorm + SwiGLU` backbone)?
3. **Q3 — Learning Signals:** Which depth schedule and supervision (`terminal`, `deep supervision`, `LiFT trajectory`, `intra-loop self-distillation`, `truncated BPTT`) yield genuine per-round refinement?
4. **Q4 — Diffusion Coupling:** How should compute split between inner loop rounds $K$ and outer denoising steps $\text{NFE}$ across noise levels $t \in [0, 1]$ (including Loop Guidance)?
5. **Q5 — Capacity &amp; Modality:** Does recurrence compound cleanly with sparse MoE capacity and multimodal dual-tower (`MoT`) architectures under matched non-embedding parameters and FLOPs?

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

# Export & preview the interactive architecture & Q0-Q5 research atlas
PYTHONPATH=. python scripts/export_site_data.py
python scripts/serve_site.py --port 8876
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
