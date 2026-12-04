# Progressive 16-GPU campaign

Compile from the real atlas, then inspect the plan (all commands run from the repository with `PYTHONPATH=.`):

```bash
python scripts/compile_atlas.py
python scripts/run_wave.py --list
python scripts/run_wave.py --wave wave1_anchors_and_core --plan
python scripts/run_wave.py --wave wave1_anchors_and_core --dry-run
```

`--plan` shows locked waves without enforcing their dependency gates; `--dry-run` enforces gates and makes no filesystem or cluster changes. Entry scripts also accept `--dry-run` before GPU binding. All 25 atlas arms are compiled, including explicitly labelled roadmap configurations; compilation does not establish that a roadmap mechanism exists.

Set `LOOPDIT_BASE_CONFIG` to a resolved copy of the base config with real assets and reference statistics; do not edit the protected base template. Set `LOOPDIT_ADM_PYTHON` to the TensorFlow Python executable for the pinned ADM FID-50K evaluator (evaluations fail fast unless finite evaluated FID metrics are produced or `LOOPDIT_ALLOW_PLACEHOLDER_EVAL=1` is explicitly set for CPU smoke tests). Set `LOOPDIT_PYTHON` if the default project Pixi interpreter differs. `KUBE_USER_NAMESPACE` and `KUEUE_USER_QUEUE` select the allocation destination. `LOOPDIT_RUNS_ROOT` sets the default root; explicit `--runs-root` takes precedence. Do not change these config inputs when resuming an existing run: config hashes and job fingerprints must match.

```bash
python scripts/run_wave.py --wave wave1_anchors_and_core --submit
```

Submission invokes `kubectl kjob create slurm --profile slurm-profile` on generated scripts with explicit SBATCH nodes, tasks and GPU requests. A slot contains at most 16 GPUs; Wave 1 uses 8+4+4 then 8+8, and Wave 2 uses 4+4+4+4, 4+4+4+4, then 8+8. One invocation submits one slot. Invoke again only after that slot completes, including evaluation. Campaign-wide reservations and a filesystem lock prevent overlapping submissions, including across waves. Independent campaigns still need a cluster queue quota if they share the same 16 GPUs.

A failed or uncertain submission leaves its reservation intact to prevent duplicate GPU allocation. Inspect the Kubernetes/Slurm job and run manifests, terminate any remaining allocation, then remove that specific `submission_<slot>.json` reservation and rerun. Workers resume the latest complete checkpoint; completed runs are skipped. Do not delete reservations for active jobs. Concurrent scheduler invocations require filesystem `flock` support.

Two-node jobs emit `#SBATCH --nodes=2`, `#SBATCH --ntasks=2`, and `#SBATCH --gpus-per-task=nvidia.com/gpu:8` (matching `kubectl kjob create slurm`), running one pod per node with eight `torchrun` processes per pod. `entry_train_16gpu_2node.sh` resolves node rank from `NODE_RANK`, `SLURM_NODEID`, `SLURM_PROCID`, or `JOB_COMPLETION_INDEX`, and rendezvous address from `MASTER_ADDR` or the Slurm node list. Each node binds only its allocated NVIDIA GPU UUIDs. Checkpoints load on CPU and save/restore per-rank RNG and data cursors cleanly across distributed resumes. Standard entry flags are `--manifest`, `--runs-root`, `--wave`, and `--arm`.

Training stores milestones and regular 10K checkpoints under `checkpoints/`, and writes `train_metrics.jsonl` directly. Milestone evaluation uses the EMA checkpoint, decoded images, NPZ samples and the existing pinned ADM evaluator. Summary files are written only after all depths finish; retries replace partial per-depth output. Evaluation currently occurs after training completes, using all retained milestones. Rank zero evaluates on one GPU; other ranks exit, so the allocation remains reserved until evaluation completes. This favors correctness over utilization. Retention is an explicit utility, not automatically applied while evaluators might be reading checkpoints.

Wave 1/2 are 100K-step quick screens (roughly 20 ImageNet epochs). Wave 4/5 reserve 16-GPU, 2×8 DDP runs: primary comparison at 400K, extension to 800K, preserving approximately 20/40/80/160-epoch checkpoints. The manifest records the 1,281,167-example epoch denominator; recompute epoch labels if using a controlled subset.

```bash
python scripts/collect_results.py --runs-root runs --campaign progressive_16gpu --export-studies docs/studies
python scripts/run_wave.py --check-gate wave1_anchors_and_core
python scripts/run_wave.py --approve-gate wave1_anchors_and_core --evidence 'Scientific review of matched budgets, FID and crossover trajectories ...'
```

Collection never automatically passes scientific gates. Approval requires every planned run completed and a review explanation. Wave 2 additionally requires `--golden-config <resolved_train.yaml>` and `--golden-checkpoint <completed_checkpoint_dir>`; this selects one exact architecture/checkpoint for the inference wave. `--force` bypasses prior-wave gating only, not capacity reservations or missing implementations. Gate review must check real numeric FID (not unresolved placeholders), paired comparisons, validation loss trajectories, measured latency and FLOPs. Training loss alone does not satisfy the roadmap's generalization/crossover claims.

Wave 3's K/NFE and guidance grid is implemented using the same Golden Core checkpoint. Noise-stage allocation and sample-level stopping remain explicitly blocked because the stable sampler API has no such hooks. MoE, MoT, symmetric MoT and MoLo jobs are also explicitly blocked: the atlas's Q5 entries currently compile to ordinary SiT configurations. Implement and validate those scientific mechanisms and their datasets/budgets before removing `blocked_reason`; a gate override cannot enable them. This infrastructure does not invent a new model or modify protected evaluators.

Private Hub sync is opt-in:

```bash
python scripts/sync_hf.py --root runs/progressive_16gpu --mode metadata --dry-run
python scripts/sync_hf.py --root runs/progressive_16gpu --mode milestones
```

The default target is `YihDu/LoopDiT-Lab-runs`; override with `--repo-id` or `LOOPDIT_HF_REPO`. Standard Hugging Face authentication is resolved by HfApi. No token is accepted as a command argument or saved in sync state. Existing public repos are refused. Metadata is allowlisted; milestones add separate lightweight `ema.pt` weights from milestone checkpoints. The trainer's `checkpoint.pt` bundles optimizer state, so it is excluded unless `--include-optimizer` or `--mode full` is selected. Full mode additionally includes complete checkpoint payloads and NPZ samples. Incomplete checkpoints, symlinks, hidden files and sync state are excluded. Digests are committed after each successful upload; retries upload only changed files. Dry-run uses no API and writes no state. `LOOPDIT_SYNC_HF=1` optionally syncs metadata after worker completion.

CPU validation:

```bash
CUDA_VISIBLE_DEVICES='' PYTHONPATH=. /home/jovyan/projects/loopdit/.pixi/envs/default/bin/pytest -q tests/
CUDA_VISIBLE_DEVICES='' PYTHONPATH=. /home/jovyan/projects/loopdit/.pixi/envs/default/bin/python scripts/guard.py
```

## Implementation file inventory

Modified: `train.py` (optional milestone, checkpoint-root and metrics-path arguments; defaults preserved). All other files below are new.

- [configs/compiled_atlas/ATLAS_REGISTRY.jsonl](../configs/compiled_atlas/ATLAS_REGISTRY.jsonl)
- [configs/compiled_atlas/BASE-D12.eval.native.yaml](../configs/compiled_atlas/BASE-D12.eval.native.yaml)
- [configs/compiled_atlas/BASE-D12.train.yaml](../configs/compiled_atlas/BASE-D12.train.yaml)
- [configs/compiled_atlas/BASE-D8.eval.native.yaml](../configs/compiled_atlas/BASE-D8.eval.native.yaml)
- [configs/compiled_atlas/BASE-D8.train.yaml](../configs/compiled_atlas/BASE-D8.train.yaml)
- [configs/compiled_atlas/BASE-TALL-D12.eval.native.yaml](../configs/compiled_atlas/BASE-TALL-D12.eval.native.yaml)
- [configs/compiled_atlas/BASE-TALL-D12.train.yaml](../configs/compiled_atlas/BASE-TALL-D12.train.yaml)
- [configs/compiled_atlas/LOOP-S2.eval.fixed_0p5.yaml](../configs/compiled_atlas/LOOP-S2.eval.fixed_0p5.yaml)
- [configs/compiled_atlas/LOOP-S2.eval.inv_total_rounds.yaml](../configs/compiled_atlas/LOOP-S2.eval.inv_total_rounds.yaml)
- [configs/compiled_atlas/LOOP-S2.train.yaml](../configs/compiled_atlas/LOOP-S2.train.yaml)
- [configs/compiled_atlas/LOOP-U2.eval.native.yaml](../configs/compiled_atlas/LOOP-U2.eval.native.yaml)
- [configs/compiled_atlas/LOOP-U2.train.yaml](../configs/compiled_atlas/LOOP-U2.train.yaml)
- [configs/compiled_atlas/LOOP-VH.eval.fixed_0p5.yaml](../configs/compiled_atlas/LOOP-VH.eval.fixed_0p5.yaml)
- [configs/compiled_atlas/LOOP-VH.eval.inv_total_rounds.yaml](../configs/compiled_atlas/LOOP-VH.eval.inv_total_rounds.yaml)
- [configs/compiled_atlas/LOOP-VH.train.yaml](../configs/compiled_atlas/LOOP-VH.train.yaml)
- [configs/compiled_atlas/LOOP-VR.eval.fixed_0p5.yaml](../configs/compiled_atlas/LOOP-VR.eval.fixed_0p5.yaml)
- [configs/compiled_atlas/LOOP-VR.eval.inv_total_rounds.yaml](../configs/compiled_atlas/LOOP-VR.eval.inv_total_rounds.yaml)
- [configs/compiled_atlas/LOOP-VR.train.yaml](../configs/compiled_atlas/LOOP-VR.train.yaml)
- [configs/compiled_atlas/MODERN-D12.eval.native.yaml](../configs/compiled_atlas/MODERN-D12.eval.native.yaml)
- [configs/compiled_atlas/MODERN-D12.train.yaml](../configs/compiled_atlas/MODERN-D12.train.yaml)
- [configs/compiled_atlas/Q1-PURE-080.eval.native.yaml](../configs/compiled_atlas/Q1-PURE-080.eval.native.yaml)
- [configs/compiled_atlas/Q1-PURE-080.train.yaml](../configs/compiled_atlas/Q1-PURE-080.train.yaml)
- [configs/compiled_atlas/Q1-ROUND-COND.eval.native.yaml](../configs/compiled_atlas/Q1-ROUND-COND.eval.native.yaml)
- [configs/compiled_atlas/Q1-ROUND-COND.train.yaml](../configs/compiled_atlas/Q1-ROUND-COND.train.yaml)
- [configs/compiled_atlas/Q1-SAND-161.eval.native.yaml](../configs/compiled_atlas/Q1-SAND-161.eval.native.yaml)
- [configs/compiled_atlas/Q1-SAND-161.train.yaml](../configs/compiled_atlas/Q1-SAND-161.train.yaml)
- [configs/compiled_atlas/Q1-VISIT-ADALN.eval.native.yaml](../configs/compiled_atlas/Q1-VISIT-ADALN.eval.native.yaml)
- [configs/compiled_atlas/Q1-VISIT-ADALN.train.yaml](../configs/compiled_atlas/Q1-VISIT-ADALN.train.yaml)
- [configs/compiled_atlas/Q1-VISIT-NORM.eval.native.yaml](../configs/compiled_atlas/Q1-VISIT-NORM.eval.native.yaml)
- [configs/compiled_atlas/Q1-VISIT-NORM.train.yaml](../configs/compiled_atlas/Q1-VISIT-NORM.train.yaml)
- [configs/compiled_atlas/Q2-ADAPT-GATE.eval.native.yaml](../configs/compiled_atlas/Q2-ADAPT-GATE.eval.native.yaml)
- [configs/compiled_atlas/Q2-ADAPT-GATE.train.yaml](../configs/compiled_atlas/Q2-ADAPT-GATE.train.yaml)
- [configs/compiled_atlas/Q2-MODERN-LOOP.eval.native.yaml](../configs/compiled_atlas/Q2-MODERN-LOOP.eval.native.yaml)
- [configs/compiled_atlas/Q2-MODERN-LOOP.train.yaml](../configs/compiled_atlas/Q2-MODERN-LOOP.train.yaml)
- [configs/compiled_atlas/Q2-REINJ-ADD.eval.native.yaml](../configs/compiled_atlas/Q2-REINJ-ADD.eval.native.yaml)
- [configs/compiled_atlas/Q2-REINJ-ADD.train.yaml](../configs/compiled_atlas/Q2-REINJ-ADD.train.yaml)
- [configs/compiled_atlas/Q2-WHOLE-CORE.eval.native.yaml](../configs/compiled_atlas/Q2-WHOLE-CORE.eval.native.yaml)
- [configs/compiled_atlas/Q2-WHOLE-CORE.train.yaml](../configs/compiled_atlas/Q2-WHOLE-CORE.train.yaml)
- [configs/compiled_atlas/Q3-DEEP-SUP.eval.native.yaml](../configs/compiled_atlas/Q3-DEEP-SUP.eval.native.yaml)
- [configs/compiled_atlas/Q3-DEEP-SUP.train.yaml](../configs/compiled_atlas/Q3-DEEP-SUP.train.yaml)
- [configs/compiled_atlas/Q3-SELF-DISTILL.eval.native.yaml](../configs/compiled_atlas/Q3-SELF-DISTILL.eval.native.yaml)
- [configs/compiled_atlas/Q3-SELF-DISTILL.train.yaml](../configs/compiled_atlas/Q3-SELF-DISTILL.train.yaml)
- [configs/compiled_atlas/Q3-TBPTT-G2.eval.native.yaml](../configs/compiled_atlas/Q3-TBPTT-G2.eval.native.yaml)
- [configs/compiled_atlas/Q3-TBPTT-G2.train.yaml](../configs/compiled_atlas/Q3-TBPTT-G2.train.yaml)
- [configs/compiled_atlas/Q3-TRAJ-SUP.eval.native.yaml](../configs/compiled_atlas/Q3-TRAJ-SUP.eval.native.yaml)
- [configs/compiled_atlas/Q3-TRAJ-SUP.train.yaml](../configs/compiled_atlas/Q3-TRAJ-SUP.train.yaml)
- [configs/compiled_atlas/Q4-K-VS-NFE.eval.native.yaml](../configs/compiled_atlas/Q4-K-VS-NFE.eval.native.yaml)
- [configs/compiled_atlas/Q4-K-VS-NFE.train.yaml](../configs/compiled_atlas/Q4-K-VS-NFE.train.yaml)
- [configs/compiled_atlas/Q4-NOISE-STAGE.eval.native.yaml](../configs/compiled_atlas/Q4-NOISE-STAGE.eval.native.yaml)
- [configs/compiled_atlas/Q4-NOISE-STAGE.train.yaml](../configs/compiled_atlas/Q4-NOISE-STAGE.train.yaml)
- [configs/compiled_atlas/Q5-LOOP-MOE.eval.native.yaml](../configs/compiled_atlas/Q5-LOOP-MOE.eval.native.yaml)
- [configs/compiled_atlas/Q5-LOOP-MOE.train.yaml](../configs/compiled_atlas/Q5-LOOP-MOE.train.yaml)
- [configs/compiled_atlas/Q5-LOOP-MOT.eval.native.yaml](../configs/compiled_atlas/Q5-LOOP-MOT.eval.native.yaml)
- [configs/compiled_atlas/Q5-LOOP-MOT.train.yaml](../configs/compiled_atlas/Q5-LOOP-MOT.train.yaml)
- [configs/waves_16gpu.yaml](../configs/waves_16gpu.yaml)
- [docs/CAMPAIGN_16GPU.md](../docs/CAMPAIGN_16GPU.md)
- [jobs/loopdit_lab/bind_allocated_gpus.sh](../jobs/loopdit_lab/bind_allocated_gpus.sh)
- [jobs/loopdit_lab/entry_eval_gpu.sh](../jobs/loopdit_lab/entry_eval_gpu.sh)
- [jobs/loopdit_lab/entry_train_16gpu_2node.sh](../jobs/loopdit_lab/entry_train_16gpu_2node.sh)
- [jobs/loopdit_lab/entry_train_ngpu.sh](../jobs/loopdit_lab/entry_train_ngpu.sh)
- [jobs/loopdit_lab/submit_kjob.sh](../jobs/loopdit_lab/submit_kjob.sh)
- [jobs/loopdit_lab/worker_eval.sh](../jobs/loopdit_lab/worker_eval.sh)
- [jobs/loopdit_lab/worker_train.sh](../jobs/loopdit_lab/worker_train.sh)
- [loopdit/storage/__init__.py](../loopdit/storage/__init__.py)
- [loopdit/storage/layout.py](../loopdit/storage/layout.py)
- [scripts/campaign_worker.py](../scripts/campaign_worker.py)
- [scripts/collect_results.py](../scripts/collect_results.py)
- [scripts/compile_atlas.py](../scripts/compile_atlas.py)
- [scripts/run_wave.py](../scripts/run_wave.py)
- [scripts/sync_hf.py](../scripts/sync_hf.py)
- [tests/test_campaign_and_storage.py](../tests/test_campaign_and_storage.py)
- [train.py](../train.py)
