# LoopDiT-Lab Contributor & Agent Conventions

Keep changes focused on modeling and empirical clarity while preserving comparability:

1. **One backbone, orthogonal switches**: Add new mechanisms as explicit config/model options on `LoopedSiT` / `LoopPlan`. When disabled, behavior must match the baseline numerically (`< 1e-6`).
2. **Keep evaluators stable**: Avoid modifying `samplers.py`, `loopdit/evaluation/metrics.py`, `loopdit/evaluation/probes.py`, or `configs/base_setting.yaml` during routine method iterations unless intentionally updating the shared benchmark.
3. **Check budgets before training**: Run `scripts/compare_configs.py` when adding comparative arms so parameter and FLOPs differences are explicit.
4. **Keep negative results**: Record study specs and run outcomes (including negative or failed runs) under `docs/studies/`.
5. **Verify on CPU before pushing**:
   ```bash
   CUDA_VISIBLE_DEVICES="" PYTHONPATH=. pytest -q tests/
   ```
