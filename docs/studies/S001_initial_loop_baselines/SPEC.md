# S001: Initial Iso-Compute, Iso-Param & Depth-Scaling Baselines

- **Study ID**: `S001_initial_loop_baselines`
- **Status**: `planned` (code & CPU equivalence gates passed; awaiting GPU throughput benchmark)
- **Protocol**: `repa_sit_linear_v1` (ImageNet-256, 4-ch scaled SD-VAE-ft-EMA latents, teacher-free linear FM velocity)
- **Budget Cap**: Pending measured `docs/THROUGHPUT.csv` via `scripts/estimate_budget.py`

## Research Question

Under strictly matched budgets on ImageNet-256 latent flow matching:
1. **Iso-Compute (`native_compute`)**: Does an 8-block sandwich looped SiT (`LOOP-U2`, `LOOP-S2`, `LOOP-VR`, `LOOP-VH`, mean 12 executed blocks) match or outperform a 12-block dense SiT (`BASE-D12`) at equal realized training FLOPs?
2. **Iso-Parameter (`native_parameters`)**: Does looping the 4-block core (`LOOP-U2`, `LOOP-S2`) outperform an 8-block dense SiT (`BASE-D8`) with identical unique parameter count, and at what training/inference FLOPs cost?
3. **Depth Distribution & Residual Scaling (`depth_distribution_and_scale`)**: How do fixed-$R$ (`LOOP-S2`), variable-$R$ with $1/R$ scaling (`LOOP-VR`), and variable-$R$ with fixed $\alpha=0.5$ (`LOOP-VH`) differ in test-time depth extrapolation ($K \in \{1,2,3,4,6,8\}$) under both `fixed_0p5` and `inv_total_rounds` inference policies?

## Arms

| Arm | Parent | Topology | Physical Blocks | Mean Executed | Residual Rule | Train $R$ | Eval Policies |
| :--- | :--- | :--- | :---: | :---: | :--- | :---: | :--- |
| `BASE-D12` | — | Dense (12) | 12 | 12 | `constant (1.0)` | `{1}` | `native` |
| `BASE-D8` | `BASE-D12` | Dense (8) | 8 | 8 | `constant (1.0)` | `{1}` | `native` |
| `LOOP-U2` | `BASE-D8` | Sandwich (2/4/2) | 8 | 12 | `constant (1.0)` | `{2}` | `native` |
| `LOOP-S2` | `LOOP-U2` | Sandwich (2/4/2) | 8 | 12 | `constant (0.5)` | `{2}` | `fixed_0p5`, `inv_total_rounds` |
| `LOOP-VR` | `LOOP-S2` | Sandwich (2/4/2) | 8 | 12 | `inv_total_rounds` | `{1, 2, 3}` | `inv_total_rounds`, `fixed_0p5` |
| `LOOP-VH` | `LOOP-S2` | Sandwich (2/4/2) | 8 | 12 | `constant (0.5)` | `{1, 2, 3}` | `fixed_0p5`, `inv_total_rounds` |

## Controlled & Adaptable

- **Controlled**: Dataset (`imagenet1k_train` 5-shard scaled bf16 latents), width (`384`, 6 heads, `patch_size=2`), optimizer (`AdamW`, `lr=1e-4`, `betas=(0.9,0.999)`, `wd=0`, `grad_clip=1.0`), `global_batch_size=256`, `ema_decay=0.9999`, deterministic `per_sample_id` eval seeds (`101, 202`), locked SD-VAE quantization, pinned ADM evaluator.
- **Adaptable**: `per_device_batch_size` and `grad_accumulation_steps` (must satisfy `world_size * per_device * grad_accum == 256`).

## Decision Rules

- **Positive signal**: If any looped arm achieves parity or better on `val-1024` paired denoising MSE and FID-5K at matched training FLOPs, or shows monotonic test-time improvement for $K > R_{\text{train}}$, prioritize P4 capacity/conditioning mechanisms (per-visit specialization, input reinjection, dropless MoE) on top of the winning parameterization.
- **Negative signal**: If all looped arms trail `BASE-D12` at iso-compute and fail to extrapolate beyond $R_{\text{train}}$, use noise-bin paired denoising probes to diagnose whether failure is readout mismatch, optimization scaling, or capacity bottleneck before expanding to P4.
