# Baseline Equivalence & Verification Report (CPU Suite)

Date: 2026-12-03 (CST)  
Protocol: `repa_sit_linear_v1` (`x_t = (1-t)x0 + t*eps`, `v = eps - x0`, clean at `t=0`, noise at `t=1`)  
Test Environment: CPU only (`CUDA_VISIBLE_DEVICES=""`), Python 3.11.18, PyTorch 2.9.1, pytest 8.4.2.

## Verified Equivalence & Correctness Gates

| Gate | Test File | Status | Notes |
|---|---|---|---|
| P0 SiT-S head dim & teacher-off | `tests/test_p0_repa_fixes.py` | PASS | `SiT_S_2` final layer = 384; `alignment_enabled=False` creates no projectors and preserves exact backbone init RNG |
| Config schema & 6-config registry | `tests/test_config_registry.py` | PASS | Unknown keys rejected; Dense `K>1` rejected; 8-ch moments vs 4-ch latent mismatch rejected; 6 configs + independent eval policy hashes compiled |
| Dense parity (non-zero fixture) | `tests/test_dense_and_r1_parity.py` | PASS | Forward, loss, input grad, and all block parameter grads match `models/sit.py::SiT` within `1e-6` |
| R=1 parity ($\alpha=1$ and $\alpha=0.5$) | `tests/test_dense_and_r1_parity.py` | PASS | $\alpha=1$ matches $P+C+Q$ dense; $\alpha=0.5$ matches scaled unroll and does NOT silently revert to $\alpha=1$ |
| Shared core gradient & `scale_scope` | `tests/test_shared_gradient.py` | PASS | Shared core grads equal sum of $R=3$ unrolled copies within `1e-5`; `sublayer` vs `whole_core` confirmed distinct |
| Prefix vs full rollout semantics | `tests/test_loop_plan_prefix.py` | PASS | `inv_total_rounds` forbids standalone prefix reuse; `constant` allows & matches; `sum_to_one` and `sum` loss norms verified |
| Objective & sampler oracle | `tests/test_objective_sampler.py` | PASS | 1-step Euler with oracle velocity recovers `x0` to `1e-12`; ODE/SDE generation identical across 1-shard vs 3-shard splits |
| Exact resume (`grad_accum=2`) | `tests/test_checkpoint_resume.py` | PASS | Continuous 4-step vs save@2+resume@2 match in model, EMA, seen_samples, and FLOPs within `1e-6`; missing `COMPLETED` marker rejected |
| 2-rank DDP (CPU `gloo`) | `tests/test_checkpoint_resume.py` | PASS | Both ranks synchronize random `R`, model weights, EMA weights, and global `seen_samples` |
| Cost oracle & cache parity | `tests/test_cost_and_cache.py` | PASS | Manual block/readout/CFG/recompute counts match ledger; `sampled_latent`, `posterior_mean_std`, `posterior_mean_logvar` (`logvar + 2*log(scale)`) and real disk shard reads verified |
| VAE decode, ADM NPZ, FID/PR & budget pipeline | `tests/test_eval_metrics_and_budget.py` | PASS | Locked `uint8` quantization & ADM `arr_0` NPZ export, FID/k-NN Precision-Recall math, ADM stdout parser, and `benchmark_throughput.py` → `THROUGHPUT.csv` → `estimate_budget.py` verified on CPU |

## Remaining GPU-Only Checks (Deferred)
- Single-GPU / multi-GPU BF16 throughput & peak memory (`THROUGHPUT.csv`).
- GPU budget estimation (training GPU-hours vs generation/FID GPU-hours).
- Pinned ADM evaluator FID/sFID/Precision/Recall smoke run once `reference_stats` is linked.
