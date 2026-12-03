"""Unified model output container for dense and looped SiT models."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

import torch


@dataclass
class ModelOutput:
    prediction_type: str
    final_prediction: torch.Tensor
    prefix_predictions: dict[int, torch.Tensor] = field(default_factory=dict)
    initial_prediction: Optional[torch.Tensor] = None
    feature_taps: dict[str, torch.Tensor] = field(default_factory=dict)
    trace_metadata: dict[str, Any] = field(default_factory=dict)
    cost_events: dict[str, Any] = field(default_factory=dict)
