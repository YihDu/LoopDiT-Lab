"""LoopedSiT: separates prepare, recurrent core execution, and readout with true parameter sharing."""
from __future__ import annotations

from typing import Any, Optional

import torch
import torch.nn as nn

from loopdit.diagnostics.trace import compute_residual_step_stats
from loopdit.models.loop_plan import LoopPlan, LoopStep, build_loop_plan, can_reuse_prefix_as_full_rollout
from loopdit.models.readout import ModelOutput
from models.sit import (
    FinalLayer,
    LabelEmbedder,
    PatchEmbed,
    SiT,
    SiTBlock,
    TimestepEmbedder,
    _make_norm,
    build_2d_rope_cache,
    get_2d_sincos_pos_embed,
)


class AdaptiveResidualGate(nn.Module):
    """State- and condition-dependent bounded multiplier 2 * sigmoid(f([mean(h), c])) in (0, 2).

    Zero-initialized final layer ensures exact multiplier == 1.0 at step 0.
    """

    def __init__(self, hidden_size: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.SiLU(),
            nn.Linear(2 * hidden_size, hidden_size, bias=True),
            nn.SiLU(),
            nn.Linear(hidden_size, 2, bias=True),
        )

    def reset_zero_output(self) -> None:
        nn.init.normal_(self.net[1].weight, std=0.02)
        nn.init.zeros_(self.net[1].bias)
        nn.init.zeros_(self.net[3].weight)
        nn.init.zeros_(self.net[3].bias)

    def forward(self, state: torch.Tensor, cond: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        pooled = state.mean(dim=1)
        gates = 2.0 * torch.sigmoid(self.net(torch.cat([pooled, cond], dim=-1)))
        g_attn = gates[:, 0].view(-1, 1, 1)
        g_mlp = gates[:, 1].view(-1, 1, 1)
        return g_attn, g_mlp


class LoopedSiT(nn.Module):
    """Unified dense/looped SiT backbone.

    - `topology_kind == "dense"`: `prelude` holds all `depth` blocks, `core` and `coda` are empty.
      Only `num_rounds == 1` is permitted.
    - `topology_kind == "sandwich"`: `prelude` (P blocks) -> `core` (C blocks repeated R times with
      true shared Parameter objects when `share_core=True`) -> `coda` (Q blocks) -> `final_layer`.
    """

    def __init__(
        self,
        *,
        topology_kind: str = "sandwich",
        depth: Optional[int] = None,
        prelude_depth: int = 2,
        core_depth: int = 4,
        coda_depth: int = 2,
        share_core: bool = True,
        input_size: int = 32,
        patch_size: int = 2,
        in_channels: int = 4,
        hidden_size: int = 384,
        num_heads: int = 6,
        mlp_ratio: float = 4.0,
        class_dropout_prob: float = 0.1,
        num_classes: int = 1000,
        qk_norm: bool = False,
        norm_type: str = "layernorm",
        ffn_type: str = "gelu",
        pos_embed_type: str = "sincos_2d",
        fused_attn: bool = True,
        prediction_type: str = "velocity",
        default_scale_scope: str = "sublayer",
        default_scale_rule: str = "constant",
        default_alpha: Optional[float] = 1.0,
        default_depth_grid: str = "none",
        adaptive_gate: bool = False,
        loop_condition_kind: str = "none",
        input_reinjection: str = "none",
        visit_capacity: int = 8,
        adaln_per_visit: bool = False,
        norm_per_visit: bool = False,
    ):
        super().__init__()
        if topology_kind not in {"dense", "sandwich"}:
            raise ValueError(f"Unsupported topology_kind: {topology_kind!r}")
        if topology_kind == "dense":
            if depth is None or depth <= 0:
                raise ValueError(f"Dense topology requires depth > 0, got {depth!r}")
            prelude_depth, core_depth, coda_depth = int(depth), 0, 0
            share_core = False
        else:
            if core_depth <= 0 or prelude_depth < 0 or coda_depth < 0:
                raise ValueError(
                    f"Invalid sandwich depths: P={prelude_depth}, C={core_depth}, Q={coda_depth}"
                )
            if not share_core:
                raise ValueError("Untied sandwich core must be instantiated explicitly as dense or separate blocks")

        self.topology_kind = topology_kind
        self.prelude_depth = int(prelude_depth)
        self.core_depth = int(core_depth)
        self.coda_depth = int(coda_depth)
        self.share_core = bool(share_core)
        self.physical_blocks = self.prelude_depth + self.core_depth + self.coda_depth

        self.input_size = int(input_size)
        self.patch_size = int(patch_size)
        self.in_channels = int(in_channels)
        self.out_channels = int(in_channels)
        self.hidden_size = int(hidden_size)
        self.num_heads = int(num_heads)
        self.mlp_ratio = float(mlp_ratio)
        self.class_dropout_prob = float(class_dropout_prob)
        self.num_classes = int(num_classes)
        self.prediction_type = prediction_type

        self.default_scale_scope = default_scale_scope
        self.default_scale_rule = default_scale_rule
        self.default_alpha = default_alpha
        self.default_depth_grid = default_depth_grid

        self.norm_type = str(norm_type)
        self.ffn_type = str(ffn_type)
        self.pos_embed_type = str(pos_embed_type)
        block_kwargs = {
            "qk_norm": qk_norm,
            "norm_type": self.norm_type,
            "ffn_type": self.ffn_type,
            "fused_attn": fused_attn,
        }
        self.x_embedder = PatchEmbed(input_size, patch_size, in_channels, hidden_size, bias=True)
        self.t_embedder = TimestepEmbedder(hidden_size)
        self.y_embedder = LabelEmbedder(num_classes, hidden_size, class_dropout_prob)
        num_patches = self.x_embedder.num_patches
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches, hidden_size), requires_grad=False)
        if self.pos_embed_type == "rope_2d":
            grid_sz = int(num_patches**0.5)
            rope_cos, rope_sin = build_2d_rope_cache(grid_sz, hidden_size // num_heads)
            self.register_buffer("_rope_cos", rope_cos, persistent=False)
            self.register_buffer("_rope_sin", rope_sin, persistent=False)
        elif self.pos_embed_type != "sincos_2d":
            raise ValueError(f"Unsupported pos_embed_type: {self.pos_embed_type!r}")

        self.prelude = nn.ModuleList(
            [SiTBlock(hidden_size, num_heads, mlp_ratio=mlp_ratio, **block_kwargs) for _ in range(self.prelude_depth)]
        )
        self.core = nn.ModuleList(
            [SiTBlock(hidden_size, num_heads, mlp_ratio=mlp_ratio, **block_kwargs) for _ in range(self.core_depth)]
        )
        self.coda = nn.ModuleList(
            [SiTBlock(hidden_size, num_heads, mlp_ratio=mlp_ratio, **block_kwargs) for _ in range(self.coda_depth)]
        )
        self.final_layer = FinalLayer(hidden_size, patch_size, self.out_channels)

        # Optional Q1/Q2 atomic mechanisms (instantiated only when enabled)
        self.use_adaptive_gate = bool(adaptive_gate)
        self.loop_condition_kind = str(loop_condition_kind)
        self.input_reinjection_kind = str(input_reinjection)
        self.visit_capacity = int(visit_capacity)
        self.adaln_per_visit = bool(adaln_per_visit)
        self.norm_per_visit = bool(norm_per_visit)

        self.adaptive_gate_module: Optional[AdaptiveResidualGate] = None
        self.loop_cond_embedder: Optional[TimestepEmbedder] = None
        self.reinject_proj: Optional[nn.Linear] = None
        self.reinject_gate: Optional[nn.Linear] = None
        self.visit_adaln: Optional[nn.ModuleList] = None
        self.visit_norms: Optional[nn.ModuleList] = None

        self.initialize_weights()
        self._init_optional_loop_mechanisms()

    def initialize_weights(self) -> None:
        def _basic_init(module: nn.Module) -> None:
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)

        self.apply(_basic_init)

        pos_embed = get_2d_sincos_pos_embed(
            self.pos_embed.shape[-1], int(self.x_embedder.num_patches**0.5)
        )
        self.pos_embed.data.copy_(torch.from_numpy(pos_embed).float().unsqueeze(0))

        w = self.x_embedder.proj.weight.data
        nn.init.xavier_uniform_(w.view([w.shape[0], -1]))
        nn.init.constant_(self.x_embedder.proj.bias, 0)

        nn.init.normal_(self.y_embedder.embedding_table.weight, std=0.02)
        nn.init.normal_(self.t_embedder.mlp[0].weight, std=0.02)
        nn.init.normal_(self.t_embedder.mlp[2].weight, std=0.02)

        for block in list(self.prelude) + list(self.core) + list(self.coda):
            nn.init.constant_(block.adaLN_modulation[-1].weight, 0)
            nn.init.constant_(block.adaLN_modulation[-1].bias, 0)

        nn.init.constant_(self.final_layer.adaLN_modulation[-1].weight, 0)
        nn.init.constant_(self.final_layer.adaLN_modulation[-1].bias, 0)
        nn.init.constant_(self.final_layer.linear.weight, 0)
        nn.init.constant_(self.final_layer.linear.bias, 0)

    def _init_optional_loop_mechanisms(self) -> None:
        """Instantiate & zero-initialize optional Q1/Q2 modules AFTER base init so disabled RNG is untouched."""
        if self.use_adaptive_gate and self.topology_kind == "sandwich":
            self.adaptive_gate_module = AdaptiveResidualGate(self.hidden_size)
            self.adaptive_gate_module.reset_zero_output()

        if self.loop_condition_kind in {"round_sinusoidal", "depth_coordinate"} and self.topology_kind == "sandwich":
            self.loop_cond_embedder = TimestepEmbedder(self.hidden_size)
            nn.init.normal_(self.loop_cond_embedder.mlp[0].weight, std=0.02)
            nn.init.zeros_(self.loop_cond_embedder.mlp[0].bias)
            nn.init.zeros_(self.loop_cond_embedder.mlp[2].weight)
            nn.init.zeros_(self.loop_cond_embedder.mlp[2].bias)
        elif self.loop_condition_kind != "none":
            raise ValueError(f"Unsupported loop_condition_kind: {self.loop_condition_kind!r}")

        if self.input_reinjection_kind == "add" and self.topology_kind == "sandwich":
            self.reinject_proj = nn.Linear(self.hidden_size, self.hidden_size, bias=False)
            nn.init.zeros_(self.reinject_proj.weight)
        elif self.input_reinjection_kind == "gated_add" and self.topology_kind == "sandwich":
            self.reinject_proj = nn.Linear(self.hidden_size, self.hidden_size, bias=False)
            self.reinject_gate = nn.Linear(self.hidden_size, self.hidden_size, bias=True)
            nn.init.eye_(self.reinject_proj.weight)
            nn.init.zeros_(self.reinject_gate.weight)
            nn.init.constant_(self.reinject_gate.bias, -10.0)  # sigmoid(-10) ~ 4.5e-5 at step 0
        elif self.input_reinjection_kind != "none":
            raise ValueError(f"Unsupported input_reinjection: {self.input_reinjection_kind!r}")

        if self.adaln_per_visit and self.topology_kind == "sandwich":
            self.visit_adaln = nn.ModuleList(
                [
                    nn.ModuleList(
                        [
                            nn.Sequential(nn.SiLU(), nn.Linear(self.hidden_size, 6 * self.hidden_size, bias=True))
                            for _ in range(self.core_depth)
                        ]
                    )
                    for _ in range(self.visit_capacity)
                ]
            )
            for visit_list in self.visit_adaln:
                for mod in visit_list:
                    nn.init.zeros_(mod[-1].weight)
                    nn.init.zeros_(mod[-1].bias)

        if self.norm_per_visit and self.topology_kind == "sandwich":
            self.visit_norms = nn.ModuleList(
                [
                    nn.ModuleList(
                        [
                            nn.ModuleList(
                                [
                                    _make_norm(self.norm_type, self.hidden_size, elementwise_affine=True),
                                    _make_norm(self.norm_type, self.hidden_size, elementwise_affine=True),
                                ]
                            )
                            for _ in range(self.core_depth)
                        ]
                    )
                    for _ in range(self.visit_capacity)
                ]
            )

    def unpatchify(self, x: torch.Tensor) -> torch.Tensor:
        c = self.out_channels
        p = self.x_embedder.patch_size[0]
        h = w = int(x.shape[1] ** 0.5)
        assert h * w == x.shape[1]
        x = x.reshape(shape=(x.shape[0], h, w, p, p, c))
        x = torch.einsum("nhwpqc->nchpwq", x)
        return x.reshape(shape=(x.shape[0], c, h * p, w * p))

    def _rope_tables(self) -> Optional[tuple[torch.Tensor, torch.Tensor]]:
        if self.pos_embed_type == "rope_2d":
            return (self._rope_cos, self._rope_sin)
        return None

    def prepare(
        self,
        x_t: torch.Tensor,
        noise_time: torch.Tensor,
        y: torch.Tensor,
        *,
        force_drop_ids: Optional[torch.Tensor] = None,
        dropout_generator: Optional[torch.Generator] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Embed inputs, apply label dropout once, and run prelude blocks."""
        state = self.x_embedder(x_t)
        if self.pos_embed_type == "sincos_2d":
            state = state + self.pos_embed
        t_emb = self.t_embedder(noise_time)
        y_emb = self.y_embedder(
            y,
            self.training,
            force_drop_ids=force_drop_ids,
            generator=dropout_generator,
        )
        cond = t_emb + y_emb
        rope = self._rope_tables()
        for block in self.prelude:
            state = block(state, cond, rope_cos_sin=rope)
        return state, cond

    def recurrent_step(
        self,
        state: torch.Tensor,
        cond: torch.Tensor,
        step: LoopStep,
        *,
        anchor_state: Optional[torch.Tensor] = None,
        record_trace: bool = False,
    ) -> tuple[torch.Tensor, Optional[dict[str, float]]]:
        """Run one pass of `self.core` with explicit scale_scope, conditioning, reinjection & gate semantics."""
        if self.topology_kind == "dense":
            raise RuntimeError("Dense topology does not support recurrent_step")

        state_in = state
        if anchor_state is not None and step.round_index > 1 and self.reinject_proj is not None:
            if self.input_reinjection_kind == "add":
                state = state + self.reinject_proj(anchor_state)
            elif self.input_reinjection_kind == "gated_add" and self.reinject_gate is not None:
                gate = torch.sigmoid(self.reinject_gate(cond)).unsqueeze(1)
                state = state + gate * self.reinject_proj(anchor_state)

        step_cond = cond
        if self.loop_cond_embedder is not None:
            if self.loop_condition_kind == "round_sinusoidal":
                coord = torch.full((state.shape[0],), float(step.round_index), device=state.device, dtype=state.dtype)
            else:
                s_val = float(step.depth_coordinate if step.depth_coordinate is not None else step.round_index / max(1, step.num_rounds))
                coord = torch.full((state.shape[0],), s_val * 1000.0, device=state.device, dtype=state.dtype)
            step_cond = cond + self.loop_cond_embedder(coord)

        g_attn_mult: float | torch.Tensor = 1.0
        g_mlp_mult: float | torch.Tensor = 1.0
        gate_diag: dict[str, float] = {}
        if self.adaptive_gate_module is not None:
            ga, gm = self.adaptive_gate_module(state, step_cond)
            g_attn_mult, g_mlp_mult = ga, gm
            if record_trace:
                gate_diag["gate_attn_mean"] = float(ga.detach().mean().item())
                gate_diag["gate_mlp_mean"] = float(gm.detach().mean().item())

        v_idx = min(step.round_index - 1, self.visit_capacity - 1)
        rope = self._rope_tables()
        if step.scale_scope == "sublayer":
            for b_idx, block in enumerate(self.core):
                n1_ov = self.visit_norms[v_idx][b_idx][0] if self.visit_norms is not None else None
                n2_ov = self.visit_norms[v_idx][b_idx][1] if self.visit_norms is not None else None
                ad_ov = self.visit_adaln[v_idx][b_idx] if self.visit_adaln is not None else None
                state = block(
                    state,
                    step_cond,
                    residual_scale_attn=step.residual_alpha_attn * g_attn_mult,
                    residual_scale_mlp=step.residual_alpha_mlp * g_mlp_mult,
                    rope_cos_sin=rope,
                    norm1_override=n1_ov,
                    norm2_override=n2_ov,
                    adaln_override=ad_ov,
                )
        elif step.scale_scope == "whole_core":
            h = state
            for b_idx, block in enumerate(self.core):
                n1_ov = self.visit_norms[v_idx][b_idx][0] if self.visit_norms is not None else None
                n2_ov = self.visit_norms[v_idx][b_idx][1] if self.visit_norms is not None else None
                ad_ov = self.visit_adaln[v_idx][b_idx] if self.visit_adaln is not None else None
                h = block(
                    h,
                    step_cond,
                    residual_scale_attn=1.0,
                    residual_scale_mlp=1.0,
                    rope_cos_sin=rope,
                    norm1_override=n1_ov,
                    norm2_override=n2_ov,
                    adaln_override=ad_ov,
                )
            alpha = 0.5 * (step.residual_alpha_attn + step.residual_alpha_mlp)
            g_core = 0.5 * (g_attn_mult + g_mlp_mult) if isinstance(g_attn_mult, torch.Tensor) else 1.0
            state = state + (alpha * g_core) * (h - state)
        else:
            raise ValueError(f"Unsupported scale_scope: {step.scale_scope!r}")

        stats = compute_residual_step_stats(state_in, state) if record_trace else None
        if stats is not None and gate_diag:
            stats.update(gate_diag)
        return state, stats

    def readout(self, state: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        """Apply coda blocks + final_layer + unpatchify."""
        h = state
        rope = self._rope_tables()
        for block in self.coda:
            h = block(h, cond, rope_cos_sin=rope)
        h = self.final_layer(h, cond)
        return self.unpatchify(h)

    def make_plan(
        self,
        num_rounds: int,
        *,
        scale_scope: Optional[str] = None,
        scale_rule: Optional[str] = None,
        alpha: Optional[float] = None,
        depth_grid: Optional[str] = None,
        request_kind: str = "full_rollout",
        requested_prefix_rounds: tuple[int, ...] = (),
    ) -> LoopPlan:
        if self.topology_kind == "dense" and num_rounds != 1:
            raise ValueError(f"Dense topology only accepts num_rounds=1, got {num_rounds}")
        resolved_rule = self.default_scale_rule if scale_rule is None else scale_rule
        resolved_alpha = self.default_alpha if (alpha is None and resolved_rule == "constant") else alpha
        return build_loop_plan(
            num_rounds=num_rounds,
            scale_scope=self.default_scale_scope if scale_scope is None else scale_scope,
            scale_rule=resolved_rule,
            alpha=resolved_alpha,
            depth_grid=self.default_depth_grid if depth_grid is None else depth_grid,
            loop_condition_budget_dependent=(self.loop_condition_kind == "depth_coordinate"),
            request_kind=request_kind,
            requested_prefix_rounds=requested_prefix_rounds,
        )

    def forward(
        self,
        x_t: torch.Tensor,
        noise_time: torch.Tensor,
        y: torch.Tensor,
        *,
        loop_plan: Optional[LoopPlan] = None,
        num_rounds: int = 1,
        force_drop_ids: Optional[torch.Tensor] = None,
        dropout_generator: Optional[torch.Generator] = None,
        record_trace: bool = False,
        return_feature_taps: bool = False,
        record_initial_readout: bool = False,
        grad_visits: Optional[int] = None,
    ) -> ModelOutput:
        if loop_plan is None:
            loop_plan = self.make_plan(num_rounds=num_rounds)
        if self.topology_kind == "dense" and loop_plan.num_rounds != 1:
            raise ValueError(f"Dense topology only allows num_rounds=1, got {loop_plan.num_rounds}")

        state, cond = self.prepare(
            x_t,
            noise_time,
            y,
            force_drop_ids=force_drop_ids,
            dropout_generator=dropout_generator,
        )
        anchor_state = state

        prefix_predictions: dict[int, torch.Tensor] = {}
        initial_prediction: Optional[torch.Tensor] = None
        feature_taps: dict[str, torch.Tensor] = {}
        round_traces: list[dict[str, Any]] = []
        prefix_set = set(loop_plan.requested_prefix_rounds)
        readout_calls = 0

        if record_initial_readout and self.topology_kind == "sandwich":
            initial_prediction = self.readout(state, cond)
            readout_calls += 1

        if self.topology_kind == "sandwich":
            first_grad_round = (
                max(1, loop_plan.num_rounds - int(grad_visits) + 1)
                if grad_visits is not None
                else 1
            )
            for step in loop_plan.steps:
                use_grad = (step.round_index >= first_grad_round)
                if not use_grad:
                    with torch.no_grad():
                        state, step_stats = self.recurrent_step(
                            state,
                            cond,
                            step,
                            anchor_state=anchor_state,
                            record_trace=record_trace,
                        )
                    state = state.detach()
                else:
                    state, step_stats = self.recurrent_step(
                        state,
                        cond,
                        step,
                        anchor_state=anchor_state,
                        record_trace=record_trace,
                    )
                if record_trace and step_stats is not None:
                    round_traces.append({"round": step.round_index, **step_stats})
                if return_feature_taps:
                    feature_taps[f"core_round_{step.round_index}"] = state.detach()
                if step.round_index in prefix_set and step.round_index < loop_plan.num_rounds:
                    prefix_predictions[step.round_index] = self.readout(state, cond)
                    readout_calls += 1
        elif return_feature_taps:
            feature_taps["prelude_end"] = state.detach()

        final_prediction = self.readout(state, cond)
        readout_calls += 1
        if loop_plan.num_rounds in prefix_set:
            prefix_predictions[loop_plan.num_rounds] = final_prediction

        executed_core_blocks = self.core_depth * (loop_plan.num_rounds if self.topology_kind == "sandwich" else 0)
        executed_coda_blocks = self.coda_depth * readout_calls
        executed_blocks = self.prelude_depth + executed_core_blocks + executed_coda_blocks

        trace_meta = loop_plan.to_metadata()
        if round_traces:
            trace_meta["round_traces"] = round_traces

        cost_events = {
            "prelude_blocks": self.prelude_depth,
            "core_blocks": executed_core_blocks,
            "coda_blocks": executed_coda_blocks,
            "executed_blocks": executed_blocks,
            "readout_calls": readout_calls,
            "prefix_readout_calls": max(0, readout_calls - 1),
            "physical_blocks": self.physical_blocks,
        }

        return ModelOutput(
            prediction_type=self.prediction_type,
            final_prediction=final_prediction,
            prefix_predictions=prefix_predictions,
            initial_prediction=initial_prediction,
            feature_taps=feature_taps,
            trace_metadata=trace_meta,
            cost_events=cost_events,
        )

    def full_rollout(
        self,
        x_t: torch.Tensor,
        noise_time: torch.Tensor,
        y: torch.Tensor,
        *,
        num_rounds: int,
        scale_scope: Optional[str] = None,
        scale_rule: Optional[str] = None,
        alpha: Optional[float] = None,
        force_drop_ids: Optional[torch.Tensor] = None,
        record_trace: bool = False,
    ) -> ModelOutput:
        plan = self.make_plan(
            num_rounds=num_rounds,
            scale_scope=scale_scope,
            scale_rule=scale_rule,
            alpha=alpha,
            request_kind="full_rollout",
        )
        return self.forward(
            x_t,
            noise_time,
            y,
            loop_plan=plan,
            force_drop_ids=force_drop_ids,
            record_trace=record_trace,
        )

    def prefix_of(
        self,
        x_t: torch.Tensor,
        noise_time: torch.Tensor,
        y: torch.Tensor,
        *,
        planned_rounds: int,
        exit_rounds: tuple[int, ...],
        as_standalone_budget: bool = False,
        scale_scope: Optional[str] = None,
        scale_rule: Optional[str] = None,
        alpha: Optional[float] = None,
        force_drop_ids: Optional[torch.Tensor] = None,
        record_trace: bool = False,
    ) -> ModelOutput:
        plan = self.make_plan(
            num_rounds=planned_rounds,
            scale_scope=scale_scope,
            scale_rule=scale_rule,
            alpha=alpha,
            request_kind="prefix_of",
            requested_prefix_rounds=exit_rounds,
        )
        if as_standalone_budget:
            for r in exit_rounds:
                if not can_reuse_prefix_as_full_rollout(plan, r):
                    raise ValueError(
                        f"Cannot reuse prefix round {r} of planned K={planned_rounds} as standalone full_rollout({r}) "
                        f"because plan has planned_budget_dependency=True (rule={plan.scale_rule})."
                    )
        return self.forward(
            x_t,
            noise_time,
            y,
            loop_plan=plan,
            force_drop_ids=force_drop_ids,
            record_trace=record_trace,
        )


def copy_weights_from_dense_sit(looped: LoopedSiT, dense: SiT) -> None:
    """Copy parameters from a dense `models.sit.SiT` into a matching `LoopedSiT`
    whose physical block count equals `len(dense.blocks)`."""
    if looped.physical_blocks != len(dense.blocks):
        raise ValueError(
            f"Physical block mismatch: looped has {looped.physical_blocks}, dense has {len(dense.blocks)}"
        )
    looped.x_embedder.load_state_dict(dense.x_embedder.state_dict())
    looped.t_embedder.load_state_dict(dense.t_embedder.state_dict())
    looped.y_embedder.load_state_dict(dense.y_embedder.state_dict())
    looped.pos_embed.data.copy_(dense.pos_embed.data)
    looped.final_layer.load_state_dict(dense.final_layer.state_dict())

    target_blocks = list(looped.prelude) + list(looped.core) + list(looped.coda)
    for dst, src in zip(target_blocks, dense.blocks):
        dst.load_state_dict(src.state_dict())


def build_model_from_config(cfg: dict[str, Any]) -> LoopedSiT:
    m = cfg["model"]
    topo = m["topology"]
    res = m["residual"]
    data = cfg["data"]
    latent_h = int(data["latent_shape"][1])
    sharing = m.get("sharing", {})
    return LoopedSiT(
        topology_kind=topo["kind"],
        depth=topo.get("depth"),
        prelude_depth=int(topo["prelude"]) if topo.get("prelude") is not None else 0,
        core_depth=int(topo["core"]) if topo.get("core") is not None else 0,
        coda_depth=int(topo["coda"]) if topo.get("coda") is not None else 0,
        share_core=bool(topo.get("share_core", False)),
        input_size=latent_h,
        patch_size=int(m["patch_size"]),
        in_channels=int(m["input_channels"]),
        hidden_size=int(m["hidden_size"]),
        num_heads=int(m["num_heads"]),
        mlp_ratio=float(m["mlp_ratio"]),
        class_dropout_prob=float(m["class_dropout_prob"]),
        num_classes=int(m["num_classes"]),
        qk_norm=bool(m.get("qk_norm", False)),
        norm_type=str(m.get("norm", "layernorm")),
        ffn_type=str(m.get("ffn", "gelu")),
        pos_embed_type=str(m.get("pos_embed", "sincos_2d")),
        fused_attn=(m.get("attention_backend", "reference") != "math_only"),
        prediction_type=str(cfg["objective"]["prediction"]),
        default_scale_scope=str(res["scope"]),
        default_scale_rule=str(res["rule"]),
        default_alpha=res.get("alpha"),
        default_depth_grid=str(cfg["loop_train"].get("depth_grid", "none")),
        adaptive_gate=bool(res.get("adaptive_gate", False)),
        loop_condition_kind=str(m.get("loop_condition", {}).get("kind", "none")),
        input_reinjection=str(m.get("state", {}).get("input_reinjection", "none")),
        visit_capacity=int(sharing.get("visit_capacity", 8)),
        adaln_per_visit=bool(sharing.get("adaln_per_visit", False)),
        norm_per_visit=bool(sharing.get("norm_per_visit", False)),
    )
