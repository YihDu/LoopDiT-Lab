# LoopDiT-Lab

Principled research infrastructure for Looped Diffusion Transformers. Core SiT/sampler components adapted from `sihyun-yu/REPA@67f71450` (MIT).

## Layout

- `models/sit.py`, `train.py`, `generate.py`, `samplers.py` — unified dense/loop entrypoints (`repa_sit_linear_v1`)
- `loopdit/` — config schema, manifest/dataset, `LoopedSiT`, `LoopPlan`, objectives, checkpoint/EMA/budget, probes & registry
- `configs/` — base setting and initial experiment registry
- `scripts/` — asset audit, config compiler, result aggregator
- `tests/` — CPU equivalence and correctness suite
- `docs/` — upstream lock, asset provenance, infra status, equivalence report
