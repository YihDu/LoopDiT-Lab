"""LoopPlan: explicitly separates budget, round index, depth coordinate, step size, and residual scaling."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional


@dataclass(frozen=True)
class LoopStep:
    num_rounds: int
    round_index: int  # 1-based index: 1 .. num_rounds
    depth_coordinate: Optional[float]
    step_size: Optional[float]
    residual_alpha_attn: float
    residual_alpha_mlp: float
    scale_scope: str  # "sublayer" | "whole_core"
    planned_budget_dependency: bool


@dataclass(frozen=True)
class LoopPlan:
    num_rounds: int
    scale_scope: str
    scale_rule: str
    planned_budget_dependency: bool
    steps: tuple[LoopStep, ...]
    request_kind: str = "full_rollout"  # "full_rollout" | "prefix_of"
    requested_prefix_rounds: tuple[int, ...] = ()

    @property
    def nominal_horizon(self) -> float:
        """Diagnostic sum of residual alphas across rounds (NOT a proven ODE time law)."""
        return sum(0.5 * (s.residual_alpha_attn + s.residual_alpha_mlp) for s in self.steps)

    def to_metadata(self) -> dict[str, Any]:
        return {
            "total_K": self.num_rounds,
            "scale_scope": self.scale_scope,
            "scale_rule": self.scale_rule,
            "planned_budget_dependency": self.planned_budget_dependency,
            "request_kind": self.request_kind,
            "requested_prefix_rounds": list(self.requested_prefix_rounds),
            "nominal_horizon": self.nominal_horizon,
            "steps": [
                {
                    "round": s.round_index,
                    "depth_s": s.depth_coordinate,
                    "delta_s": s.step_size,
                    "alpha_attn": s.residual_alpha_attn,
                    "alpha_mlp": s.residual_alpha_mlp,
                }
                for s in self.steps
            ],
        }


def build_loop_plan(
    num_rounds: int,
    *,
    scale_scope: str = "sublayer",
    scale_rule: str = "constant",
    alpha: Optional[float] = 1.0,
    alpha_attn: Optional[float] = None,
    alpha_mlp: Optional[float] = None,
    depth_grid: str = "none",
    loop_condition_budget_dependent: bool = False,
    request_kind: str = "full_rollout",
    requested_prefix_rounds: tuple[int, ...] = (),
) -> LoopPlan:
    if not isinstance(num_rounds, int) or num_rounds < 1:
        raise ValueError(f"num_rounds must be an int >= 1, got {num_rounds!r}")
    if scale_scope not in {"sublayer", "whole_core"}:
        raise ValueError(f"Unsupported scale_scope: {scale_scope!r}")
    if scale_rule not in {"constant", "inv_total_rounds"}:
        raise ValueError(f"Unsupported scale_rule: {scale_rule!r}")
    if request_kind not in {"full_rollout", "prefix_of"}:
        raise ValueError(f"Unsupported request_kind: {request_kind!r}")

    for r in requested_prefix_rounds:
        if not (1 <= r <= num_rounds):
            raise ValueError(f"Requested prefix round {r} out of bounds [1, {num_rounds}]")

    if scale_rule == "inv_total_rounds":
        base_alpha = 1.0 / float(num_rounds)
        scale_depends_on_budget = True
    else:
        if alpha is None:
            raise ValueError("constant scale_rule requires numeric alpha")
        base_alpha = float(alpha)
        scale_depends_on_budget = False

    a_attn = float(alpha_attn) if alpha_attn is not None else base_alpha
    a_mlp = float(alpha_mlp) if alpha_mlp is not None else base_alpha

    depth_depends_on_budget = depth_grid != "none"
    planned_budget_dependency = bool(
        scale_depends_on_budget or depth_depends_on_budget or loop_condition_budget_dependent
    )

    steps: list[LoopStep] = []
    for r in range(1, num_rounds + 1):
        if depth_grid == "uniform":
            delta_s = 1.0 / float(num_rounds)
            depth_s = float(r) / float(num_rounds)
        elif depth_grid == "none":
            delta_s = None
            depth_s = None
        else:
            raise ValueError(f"Unsupported depth_grid: {depth_grid!r}")

        steps.append(
            LoopStep(
                num_rounds=num_rounds,
                round_index=r,
                depth_coordinate=depth_s,
                step_size=delta_s,
                residual_alpha_attn=a_attn,
                residual_alpha_mlp=a_mlp,
                scale_scope=scale_scope,
                planned_budget_dependency=planned_budget_dependency,
            )
        )

    return LoopPlan(
        num_rounds=num_rounds,
        scale_scope=scale_scope,
        scale_rule=scale_rule,
        planned_budget_dependency=planned_budget_dependency,
        steps=tuple(steps),
        request_kind=request_kind,
        requested_prefix_rounds=tuple(sorted(set(requested_prefix_rounds))),
    )


def can_reuse_prefix_as_full_rollout(plan: LoopPlan, exit_round: int) -> bool:
    """Return True only when an exit_round prefix of `plan` is mathematically identical
    to an independent `full_rollout(exit_round)`."""
    if exit_round == plan.num_rounds:
        return True
    if not (1 <= exit_round < plan.num_rounds):
        return False
    return not plan.planned_budget_dependency
