from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List

import torch


@dataclass
class EpisodeSpec:
    """Specification for a single real student episode."""

    task_type: str  # "classification" | "detection" | "ner"
    config_path: str


@dataclass
class Transition:
    """One step of experience collected from the environment."""

    g_model: torch.Tensor
    g_progress: torch.Tensor
    z_list: List[torch.Tensor]
    action_w: torch.Tensor
    action_eta: torch.Tensor
    action_u: torch.Tensor
    log_prob: float
    value: float
    reward: float
    cost: float
    done: bool
    value_next: float | None = None
    advantage: float | None = None
    return_: float | None = None
    info: Dict | None = field(default_factory=dict)


@dataclass
class Trajectory:
    """A full episode of interactions."""

    spec: EpisodeSpec
    transitions: List[Transition]
    episode_reward: float
    episode_cost: float
    budget0: float | None = None
    policy_version: int | None = None
    episode_index: int | None = None
