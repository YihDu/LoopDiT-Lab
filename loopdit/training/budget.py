"""Explicit compute and wallclock cost ledger (FLOPs = 2 * MAC)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any


def estimate_sit_block_flops(num_tokens: int, hidden_size: int, mlp_ratio: float = 4.0) -> int:
    """Analytical forward FLOPs (2 * MAC) for one SiTBlock per sample.

    Covers: QKV proj, attention matmuls (QK^T + AV), output proj, MLP fc1/fc2,
    and adaLN modulation linear (D -> 6D). Excludes LayerNorm/SiLU/GELU elementwise ops.
    """
    n = int(num_tokens)
    d = int(hidden_size)
    mlp_h = int(d * mlp_ratio)

    qkv = 2 * n * d * (3 * d)
    attn_qk = 2 * n * n * d
    attn_av = 2 * n * n * d
    attn_out = 2 * n * d * d
    mlp_fc1 = 2 * n * d * mlp_h
    mlp_fc2 = 2 * n * mlp_h * d
    adaln = 2 * d * (6 * d)
    return int(qkv + attn_qk + attn_av + attn_out + mlp_fc1 + mlp_fc2 + adaln)


def estimate_sit_head_and_embed_flops(
    *,
    num_tokens: int,
    hidden_size: int,
    in_channels: int,
    patch_size: int,
    out_channels: int,
) -> tuple[int, int]:
    """Return (embed_flops_per_sample, final_layer_flops_per_sample) under FLOPs = 2 * MAC."""
    n = int(num_tokens)
    d = int(hidden_size)
    patch_dim = int(in_channels) * int(patch_size) * int(patch_size)
    out_dim = int(out_channels) * int(patch_size) * int(patch_size)
    embed_flops = 2 * n * patch_dim * d + 2 * (256 * d + d * d)
    final_flops = 2 * n * d * out_dim + 2 * d * (2 * d)
    return int(embed_flops), int(final_flops)


def estimate_sit_forward_flops(
    *,
    batch_size: int,
    num_tokens: int,
    hidden_size: int,
    mlp_ratio: float,
    in_channels: int,
    patch_size: int,
    out_channels: int,
    prelude_blocks: int,
    core_blocks: int,
    coda_blocks: int,
    readout_calls: int = 1,
    cfg_branches: int = 1,
    teacher_flops_per_sample: int = 0,
) -> dict[str, Any]:
    """Structured forward FLOPs estimate distinguishing embed, prelude/core/coda, readout, CFG, and teacher."""
    block_f = estimate_sit_block_flops(num_tokens, hidden_size, mlp_ratio)
    embed_f, final_f = estimate_sit_head_and_embed_flops(
        num_tokens=num_tokens,
        hidden_size=hidden_size,
        in_channels=in_channels,
        patch_size=patch_size,
        out_channels=out_channels,
    )
    eff_b = int(batch_size) * int(cfg_branches)
    prelude_f = eff_b * int(prelude_blocks) * block_f
    core_f = eff_b * int(core_blocks) * block_f
    coda_f = eff_b * int(coda_blocks) * block_f
    final_total_f = eff_b * int(readout_calls) * final_f
    embed_total_f = eff_b * embed_f
    teacher_total_f = int(batch_size) * int(teacher_flops_per_sample)
    total_forward = embed_total_f + prelude_f + core_f + coda_f + final_total_f + teacher_total_f
    return {
        "accounting_kind": "estimated",
        "flop_per_mac": 2,
        "excluded_ops": ["layernorm", "gelu", "silu", "softmax", "residual_add"],
        "embed_flops": int(embed_total_f),
        "prelude_flops": int(prelude_f),
        "core_flops": int(core_f),
        "coda_flops": int(coda_f),
        "final_head_flops": int(final_total_f),
        "teacher_flops": int(teacher_total_f),
        "total_forward_flops": int(total_forward),
    }


@dataclass
class CostLedger:
    """Cumulative training/evaluation compute and event ledger."""

    optimizer_updates: int = 0
    seen_samples: int = 0
    executed_block_sample_calls: int = 0
    readout_sample_calls: int = 0
    prefix_readout_sample_calls: int = 0
    estimated_forward_flops: int = 0
    estimated_backward_flops: int = 0
    estimated_recompute_flops: int = 0
    estimated_teacher_flops: int = 0
    measured_wallclock_seconds: float = 0.0

    @property
    def estimated_total_train_flops(self) -> int:
        return (
            self.estimated_forward_flops
            + self.estimated_backward_flops
            + self.estimated_recompute_flops
            + self.estimated_teacher_flops
        )

    def record_train_microbatch(
        self,
        *,
        batch_size: int,
        cost_events: dict[str, Any],
        forward_breakdown: dict[str, Any],
        activation_checkpointing: bool = False,
        backward_to_forward_ratio: float = 2.0,
    ) -> None:
        fwd_model = int(forward_breakdown["total_forward_flops"]) - int(forward_breakdown["teacher_flops"])
        bwd_model = int(round(fwd_model * float(backward_to_forward_ratio)))
        recompute = fwd_model if activation_checkpointing else 0

        self.seen_samples += int(batch_size)
        self.executed_block_sample_calls += int(batch_size) * int(cost_events["executed_blocks"])
        self.readout_sample_calls += int(batch_size) * int(cost_events["readout_calls"])
        self.prefix_readout_sample_calls += int(batch_size) * int(cost_events.get("prefix_readout_calls", 0))
        self.estimated_forward_flops += fwd_model
        self.estimated_backward_flops += bwd_model
        self.estimated_recompute_flops += recompute
        self.estimated_teacher_flops += int(forward_breakdown["teacher_flops"])

    def record_optimizer_step(self, wallclock_delta_sec: float = 0.0) -> None:
        self.optimizer_updates += 1
        self.measured_wallclock_seconds += float(wallclock_delta_sec)

    def state_dict(self) -> dict[str, Any]:
        return {
            "accounting_kind": "estimated_flops_and_measured_wallclock",
            "flop_per_mac": 2,
            "optimizer_updates": self.optimizer_updates,
            "seen_samples": self.seen_samples,
            "executed_block_sample_calls": self.executed_block_sample_calls,
            "readout_sample_calls": self.readout_sample_calls,
            "prefix_readout_sample_calls": self.prefix_readout_sample_calls,
            "estimated_forward_flops": self.estimated_forward_flops,
            "estimated_backward_flops": self.estimated_backward_flops,
            "estimated_recompute_flops": self.estimated_recompute_flops,
            "estimated_teacher_flops": self.estimated_teacher_flops,
            "estimated_total_train_flops": self.estimated_total_train_flops,
            "measured_wallclock_seconds": self.measured_wallclock_seconds,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.optimizer_updates = int(state["optimizer_updates"])
        self.seen_samples = int(state["seen_samples"])
        self.executed_block_sample_calls = int(state["executed_block_sample_calls"])
        self.readout_sample_calls = int(state["readout_sample_calls"])
        self.prefix_readout_sample_calls = int(state["prefix_readout_sample_calls"])
        self.estimated_forward_flops = int(state["estimated_forward_flops"])
        self.estimated_backward_flops = int(state["estimated_backward_flops"])
        self.estimated_recompute_flops = int(state["estimated_recompute_flops"])
        self.estimated_teacher_flops = int(state["estimated_teacher_flops"])
        self.measured_wallclock_seconds = float(state["measured_wallclock_seconds"])
