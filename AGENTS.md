# LoopDiT-Lab Agent & Research Protocol

`LoopDiT-Lab` is a principled research infrastructure for Looped Diffusion Transformers under `repa_sit_linear_v1`.
All human and agent contributors follow this protocol to keep comparisons fair, reproducible, and auditable.

## 1. Core Principles

1. **One readable model, orthogonal switches**: Add loop/capacity/conditioning mechanisms as explicit fields on `LoopedSiT` / `LoopPlan` and `configs/base_setting.yaml` rather than duplicating model files. Every new mechanism must be **bit-for-bit neutral when disabled** and covered by a CPU parity test.
2. **Pre-flight budget contracts before GPU runs**: Always run `PYTHONPATH=. python scripts/compare_configs.py <ref.yaml> <cand.yaml>` on CPU before launching a comparative run. Analytical budget parity (`unique_params`, `train_flops_per_update`, `gen_flops_per_sample`) never implies a quality result; actual quality comes only from recorded runs.
3. **Repo-native study ledger (`docs/studies/`)**: Do **not** use GitHub Issues as an experiment tracker. Record every study in `docs/studies/index.jsonl`, its pre-registered spec in `docs/studies/<study_id>/SPEC.md`, and every run (including failed or negative runs) in `docs/studies/<study_id>/runs.jsonl`. Never delete failed run records.
4. **Strict separation of train vs. eval policies**: Never retrain duplicate checkpoints for different inference scaling policies (`fixed_0p5` vs. `inv_total_rounds`). Keep `train_config_hash` and `eval_config_hash` distinct.

## 2. Protected Paths (Immutable Evaluators & Contracts)

The following paths define the scientific ruler and must **not** be modified during routine experiment or method iterations unless explicitly approved by the human:

- `AGENTS.md`
- `scripts/guard.py`
- `samplers.py`
- `loopdit/evaluation/metrics.py`
- `loopdit/evaluation/probes.py`
- `configs/base_setting.yaml`
- `docs/ASSETS.json`
- `docs/UPSTREAMS.lock.json`

Run `PYTHONPATH=. python scripts/guard.py --base origin/main` before committing or opening a PR to verify protected paths and repository hygiene.

## 3. Hard Human Approval Gates

Stop and ask the human before proceeding past any of these 4 gates:

1. **Changing scientific rulers or specs**: Editing any protected path above, or altering an active study's `Arms`, `Controlled`, or `Comparison Contract` in `docs/studies/<study_id>/SPEC.md`.
2. **GPU budget commitment**: Launching GPU training/generation beyond a short smoke test, or exceeding a study's `budget_cap_gpu_hours`.
3. **Merging / publishing external artifacts**: Pushing to external model hubs or publishing private results to public pages.
4. **Concluding a study**: Marking a study `completed` or `abandoned` in `docs/studies/index.jsonl` with a scientific conclusion.

## 4. Standard Verification Commands (CPU)

```bash
# 1. Full CPU equivalence, gradient, resume, eval & DDP test suite
CUDA_VISIBLE_DEVICES="" PYTHONPATH=. pytest -q tests/

# 2. Recompile experiment configs & verify lineage
PYTHONPATH=. python scripts/compile_experiments.py
PYTHONPATH=. python scripts/lineage.py

# 3. Pre-flight budget comparison (example: LOOP-S2 vs BASE-D12)
PYTHONPATH=. python scripts/compare_configs.py \
  configs/compiled/BASE-D12.train.yaml \
  configs/compiled/LOOP-S2.train.yaml

# 4. Export static dashboard data
PYTHONPATH=. python scripts/export_site_data.py

# 5. Repository guard check
PYTHONPATH=. python scripts/guard.py
```
