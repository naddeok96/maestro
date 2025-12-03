"""Curriculum learning schedulers for experiments."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch


DatasetName = str


@dataclass
class SegmentMetrics:
    """Metrics after a segment finishes."""

    per_dataset_score: Dict[DatasetName, float]
    macro_score: float
    segment_idx: int


class BaseScheduler:
    """Base class for curriculum schedulers."""

    def __init__(self, dataset_names: List[DatasetName], base_lr: float = 1e-3):
        self.dataset_names = dataset_names
        self.base_lr = base_lr

    def step(self, metrics: Optional[SegmentMetrics]) -> Tuple[np.ndarray, float, float]:
        """Return (weights, lr, usage) for the next segment."""
        raise NotImplementedError


class UniformScheduler(BaseScheduler):
    """Always use uniform mixture over datasets/difficulties."""

    def __init__(
        self,
        dataset_names: List[DatasetName],
        base_lr: float = 1e-3,
        usage: float = 1.0,
    ):
        super().__init__(dataset_names, base_lr)
        self.usage = usage
        self.N = len(dataset_names)
        self.uniform_w = np.ones(self.N) / self.N

    def step(self, metrics: Optional[SegmentMetrics]) -> Tuple[np.ndarray, float, float]:
        w_t = self.uniform_w.copy()
        lr_t = self.base_lr
        u_t = self.usage
        return w_t, lr_t, u_t


class EasyToHardScheduler(BaseScheduler):
    """Gradually shift focus from easy to hard examples."""

    def __init__(
        self,
        dataset_names: List[DatasetName],
        difficulty: Dict[DatasetName, float],
        total_segments: int,
        base_lr: float = 1e-3,
        usage: float = 1.0,
    ):
        super().__init__(dataset_names, base_lr)
        self.usage = usage
        self.total_segments = total_segments
        self.difficulty = np.array([difficulty[name] for name in dataset_names])
        self.easy_weight = 1.0 / (1.0 + self.difficulty * 3.0)
        self.easy_weight /= self.easy_weight.sum()
        self.hard_weight = (self.difficulty**2).astype(float)
        self.hard_weight /= self.hard_weight.sum()

    def step(self, metrics: Optional[SegmentMetrics]) -> Tuple[np.ndarray, float, float]:
        if metrics is None:
            alpha = 0.0
        else:
            alpha = ((metrics.segment_idx + 1) / max(1, self.total_segments - 1)) ** 2
        w_t = (1 - alpha) * self.easy_weight + alpha * self.hard_weight
        w_t /= w_t.sum()
        lr_t = self.base_lr
        u_t = self.usage
        return w_t, lr_t, u_t


class HardToEasyScheduler(BaseScheduler):
    """Start with hard examples, gradually shift to easy."""

    def __init__(
        self,
        dataset_names: List[DatasetName],
        difficulty: Dict[DatasetName, float],
        total_segments: int,
        base_lr: float = 1e-3,
        usage: float = 1.0,
    ):
        super().__init__(dataset_names, base_lr)
        self.usage = usage
        self.total_segments = total_segments
        self.difficulty = np.array([difficulty[name] for name in dataset_names])
        self.easy_weight = 1.0 / (1.0 + self.difficulty * 3.0)
        self.easy_weight /= self.easy_weight.sum()
        self.hard_weight = (self.difficulty**2).astype(float)
        self.hard_weight /= self.hard_weight.sum()

    def step(self, metrics: Optional[SegmentMetrics]) -> Tuple[np.ndarray, float, float]:
        if metrics is None:
            alpha = 0.0
        else:
            alpha = (metrics.segment_idx + 1) / max(1, self.total_segments - 1)
        w_t = (1 - alpha) * self.hard_weight + alpha * self.easy_weight
        w_t /= w_t.sum()
        lr_t = self.base_lr
        u_t = self.usage
        return w_t, lr_t, u_t


class LinUCBScheduler(BaseScheduler):
    """Use LinUCB to adaptively select difficulty emphasis."""

    def __init__(
        self,
        dataset_names: List[DatasetName],
        total_segments: int,
        alpha: float = 1.0,
        ctx_dim: int = 3,
        base_lr: float = 1e-3,
        usage: float = 1.0,
    ):
        super().__init__(dataset_names, base_lr)
        self.usage = usage
        self.total_segments = total_segments
        self.alpha = alpha
        self.ctx_dim = ctx_dim
        self.N = len(dataset_names)
        self.A = [np.eye(ctx_dim) for _ in range(self.N)]
        self.b = [np.zeros(ctx_dim) for _ in range(self.N)]
        self.last_contexts = None
        self.last_choice = None
        self.last_macro_score = None

    def _context_vector(self, dataset_idx: int, metrics: Optional[SegmentMetrics]) -> np.ndarray:
        if metrics is None:
            return np.array([0.0, 0.0, 1.0])
        name = self.dataset_names[dataset_idx]
        score = metrics.per_dataset_score.get(name, 0.0)
        t_norm = metrics.segment_idx / max(1, self.total_segments - 1)
        return np.array([score, t_norm, 1.0])

    def step(self, metrics: Optional[SegmentMetrics]) -> Tuple[np.ndarray, float, float]:
        if self.last_contexts is not None and metrics is not None and self.last_choice is not None:
            reward = metrics.macro_score - (self.last_macro_score or 0.0)
            reward = float(reward)
            i = self.last_choice
            x = self.last_contexts[i]
            self.A[i] += np.outer(x, x)
            self.b[i] += reward * x

        contexts = np.stack([self._context_vector(i, metrics) for i in range(self.N)], axis=0)

        ucb_values = []
        for i in range(self.N):
            A_inv = np.linalg.inv(self.A[i])
            theta = A_inv @ self.b[i]
            x = contexts[i]
            mean = theta @ x
            ci = self.alpha * np.sqrt(x @ A_inv @ x)
            ucb_values.append(mean + ci)

        ucb_values = np.array(ucb_values)
        chosen_idx = int(np.argmax(ucb_values))
        focus_weight = 0.85
        w_t = np.ones(self.N) * ((1 - focus_weight) / max(self.N - 1, 1))
        w_t[chosen_idx] = focus_weight

        self.last_contexts = contexts
        self.last_choice = chosen_idx
        self.last_macro_score = metrics.macro_score if metrics is not None else 0.0

        lr_t = self.base_lr
        u_t = self.usage
        return w_t, lr_t, u_t


class ThompsonScheduler(BaseScheduler):
    """Probabilistic bandit using Thompson sampling with Beta priors."""

    def __init__(
        self,
        dataset_names: List[DatasetName],
        base_lr: float = 1e-3,
        usage: float = 1.0,
    ):
        super().__init__(dataset_names, base_lr)
        self.usage = usage
        self.N = len(dataset_names)
        self.alpha = np.ones(self.N)
        self.beta = np.ones(self.N)
        self.prev_scores: Optional[Dict[DatasetName, float]] = None

    def step(self, metrics: Optional[SegmentMetrics]) -> Tuple[np.ndarray, float, float]:
        if metrics is not None and self.prev_scores is not None:
            for i, name in enumerate(self.dataset_names):
                prev = self.prev_scores.get(name, 0.0)
                curr = metrics.per_dataset_score.get(name, prev)
                improved = curr > prev + 1e-6
                if improved:
                    self.alpha[i] += 1
                else:
                    self.beta[i] += 1

        samples = np.random.beta(self.alpha, self.beta)
        chosen_idx = int(np.argmax(samples))

        focus_weight = 0.85
        w_t = np.ones(self.N) * ((1 - focus_weight) / max(self.N - 1, 1))
        w_t[chosen_idx] = focus_weight

        self.prev_scores = metrics.per_dataset_score.copy() if metrics is not None else None

        lr_t = self.base_lr
        u_t = self.usage
        return w_t, lr_t, u_t


@dataclass
class PBTAgentState:
    """State for a single PBT agent."""

    lr: float
    mix_temp: float
    score: float = -np.inf


class PBTScheduler:
    """Simplified PBT that tunes LR and mixture temperature."""

    def __init__(
        self,
        dataset_names: List[DatasetName],
        population_size: int = 8,
        base_lr: float = 1e-3,
        exploit_interval: int = 5,
        difficulty_scores: Optional[Dict[DatasetName, float]] = None,
    ):
        # Each agent controls (lr, mix_temp), which in turn shapes the
        # curriculum weights over dataset_names.
        self.dataset_names = list(dataset_names)
        self.population_size = population_size
        self.exploit_interval = exploit_interval
        self.segment_counter = 0
        self.base_lr = base_lr
        self.agents: List[PBTAgentState] = [
            PBTAgentState(
                lr=float(base_lr * np.random.uniform(0.5, 2.0)),
                mix_temp=float(np.random.uniform(0.5, 2.0)),
            )
            for _ in range(population_size)
        ]
        # Tracks the agent to be used next (round-robin) and the one that
        # produced the previous segment for credit assignment.
        self.current_agent_idx: int = -1
        self.last_agent_idx: Optional[int] = None

        if difficulty_scores:
            self.difficulty_scores_vec = np.array(
                [float(difficulty_scores.get(name, idx + 1)) for idx, name in enumerate(self.dataset_names)],
                dtype=float,
            )
        else:
            # Fallback: monotonic difficulty ordering.
            self.difficulty_scores_vec = np.arange(1, len(self.dataset_names) + 1, dtype=float)

    def _weights_for_agent(self, agent: PBTAgentState) -> np.ndarray:
        """Convert mix_temp + difficulty scores into a probability vector."""
        N = len(self.dataset_names)
        if N == 0:
            return np.array([], dtype=float)
        temp = max(float(agent.mix_temp), 1e-3)
        raw = -self.difficulty_scores_vec / temp
        raw -= raw.max()  # numerical stability
        w = np.exp(raw)
        total = float(w.sum())
        if total <= 0.0:
            return np.ones(N, dtype=float) / max(N, 1)
        return w / total

    def exploit_and_explore(self) -> None:
        # Standard PBT: copy params from top half into bottom half and jitter.
        self.agents.sort(key=lambda a: a.score, reverse=True)
        half = self.population_size // 2
        for i in range(half, self.population_size):
            source = self.agents[np.random.randint(0, half)]
            self.agents[i].lr = float(source.lr * np.random.choice([0.8, 1.2]))
            self.agents[i].mix_temp = float(max(0.1, source.mix_temp * np.random.choice([0.8, 1.2])))
            # Reset scores so exploited agents must re-earn their rank.
            self.agents[i].score = -np.inf

    def step(self, metrics: Optional[SegmentMetrics]) -> Tuple[np.ndarray, float, float]:
        # Single-model setting: we trial agents sequentially and reuse the
        # weights, so scores come from the agent used in the last segment.
        # 1) Attribute reward to the agent that ran the previous segment.
        if metrics is not None and self.last_agent_idx is not None:
            self.agents[int(self.last_agent_idx)].score = float(metrics.macro_score)

        # 2) Periodically exploit/explore across the population.
        self.segment_counter += 1
        if self.segment_counter > 0 and self.exploit_interval > 0:
            if self.segment_counter % self.exploit_interval == 0:
                self.exploit_and_explore()

        # 3) Select next agent (round-robin to guarantee coverage).
        if self.population_size == 0:
            w_fallback = np.ones(len(self.dataset_names), dtype=float)
            w_fallback /= max(float(w_fallback.sum()), 1.0)
            return w_fallback, float(self.base_lr), 1.0

        self.current_agent_idx = (self.current_agent_idx + 1) % self.population_size
        self.last_agent_idx = self.current_agent_idx
        agent = self.agents[self.current_agent_idx]

        w_t = self._weights_for_agent(agent)
        lr_t = float(agent.lr)
        u_t = 1.0
        return w_t, lr_t, u_t


@dataclass
class BOHBConfig:
    """Configuration for BOHB search."""

    lr: float
    weight_decay: float
    mix_temp: float = 1.0


class BOHBScheduler:
    """Simplified BOHB using successive halving with random search."""

    def __init__(
        self,
        dataset_names: List[DatasetName],
        num_configs: int = 16,
        max_budget: int = 27,
        base_lr: float = 1e-3,
        difficulty_scores: Optional[Dict[DatasetName, float]] = None,
        eta: int = 3,
    ):
        self.dataset_names = list(dataset_names)
        self.num_configs = num_configs
        self.max_budget = max_budget
        self.base_lr = base_lr
        # Budgets per stage (segments per config). Default is a single
        # Hyperband-like bracket [3, 9, max_budget].
        self.budgets = [3, 9, max_budget]
        self.eta = max(int(eta), 2)
        self.current_stage = 0
        self.current_active_idx = 0
        self.last_config_idx: Optional[int] = None

        self.configs = self._sample_configs(num_configs)
        self.config_scores = np.full(self.num_configs, -np.inf, dtype=float)
        self.config_budget_used = np.zeros(self.num_configs, dtype=int)
        self.active_configs: List[int] = list(range(self.num_configs))

        if difficulty_scores:
            self.difficulty_scores_vec = np.array(
                [float(difficulty_scores.get(name, idx + 1)) for idx, name in enumerate(self.dataset_names)],
                dtype=float,
            )
        else:
            self.difficulty_scores_vec = np.arange(1, len(self.dataset_names) + 1, dtype=float)

    def _sample_configs(self, n: int) -> List[BOHBConfig]:
        configs = []
        for _ in range(n):
            lr = 10 ** np.random.uniform(-4, -2)
            wd = 10 ** np.random.uniform(-5, -3)
            temp = np.random.uniform(0.5, 2.0)
            configs.append(BOHBConfig(lr=lr, weight_decay=wd, mix_temp=temp))
        return configs

    def _weights_for_config(self, cfg: BOHBConfig) -> np.ndarray:
        """Map a config's mix_temp into difficulty weights."""
        N = len(self.dataset_names)
        if N == 0:
            return np.array([], dtype=float)
        temp = max(float(cfg.mix_temp), 1e-3)
        raw = -self.difficulty_scores_vec / temp
        raw -= raw.max()
        w = np.exp(raw)
        total = float(w.sum())
        if total <= 0.0:
            return np.ones(N, dtype=float) / max(N, 1)
        return w / total

    def step(self, metrics: Optional[SegmentMetrics]) -> Tuple[np.ndarray, float, float]:
        """Successive halving across random (lr, mix_temp) configs.

        We run a single Hyperband-style bracket sequentially because the
        same model is reused across segments.
        """
        # 1) Credit assignment for the config that just finished.
        if metrics is not None and self.last_config_idx is not None:
            idx = int(self.last_config_idx)
            self.config_scores[idx] = max(float(self.config_scores[idx]), float(metrics.macro_score))
            self.config_budget_used[idx] += 1

        # 2) If all active configs consumed current stage budget, halve.
        stage_budget = int(self.budgets[self.current_stage])
        if self.active_configs:
            all_full = all(self.config_budget_used[i] >= stage_budget for i in self.active_configs)
        else:
            all_full = False

        while all_full and len(self.active_configs) > 1:
            ranked = sorted(self.active_configs, key=lambda i: float(self.config_scores[i]), reverse=True)
            keep_count = max(1, int(np.ceil(len(ranked) / float(self.eta))))
            self.active_configs = ranked[:keep_count]

            if self.current_stage + 1 < len(self.budgets):
                self.current_stage += 1
                stage_budget = int(self.budgets[self.current_stage])
                self.current_active_idx = 0
                all_full = all(self.config_budget_used[i] >= stage_budget for i in self.active_configs)
            else:
                # Last stage reached; keep the best config indefinitely.
                self.active_configs = [self.active_configs[0]]
                break

        if not self.active_configs:
            # Fallback: restart search if something went wrong.
            self.active_configs = list(range(self.num_configs))
            self.current_stage = 0
            self.current_active_idx = 0
            stage_budget = int(self.budgets[self.current_stage])

        # 3) Choose next config within current stage (round-robin).
        config_idx = None
        if self.active_configs:
            for _ in range(len(self.active_configs)):
                cand = self.active_configs[self.current_active_idx]
                self.current_active_idx = (self.current_active_idx + 1) % len(self.active_configs)
                if self.config_budget_used[cand] < stage_budget:
                    config_idx = cand
                    break
            if config_idx is None:
                # All configs finished this stage; keep best of active set.
                config_idx = max(self.active_configs, key=lambda i: float(self.config_scores[i]))
        else:
            config_idx = 0

        self.last_config_idx = config_idx

        cfg = self.configs[config_idx]
        w_t = self._weights_for_config(cfg)
        lr_t = float(cfg.lr)
        u_t = 1.0
        return w_t, lr_t, u_t


def get_scheduler(
    name: str,
    dataset_names: List[str],
    difficulty_scores: Optional[Dict[str, float]] = None,
    total_segments: int = 20,
    base_lr: float = 1e-3,
    **kwargs,
) -> BaseScheduler:
    """Factory function to create curriculum scheduler by name."""

    name = name.lower().replace("-", "_")
    if name == "uniform":
        return UniformScheduler(dataset_names=dataset_names, base_lr=base_lr, usage=kwargs.get("usage", 1.0))
    if name == "easy_to_hard":
        if difficulty_scores is None:
            difficulty_scores = {"easy": 0.1, "medium": 0.5, "hard": 0.9}
        return EasyToHardScheduler(
            dataset_names=dataset_names,
            difficulty=difficulty_scores,
            total_segments=total_segments,
            base_lr=base_lr,
            usage=kwargs.get("usage", 1.0),
        )
    if name == "hard_to_easy":
        if difficulty_scores is None:
            difficulty_scores = {"easy": 0.1, "medium": 0.5, "hard": 0.9}
        return HardToEasyScheduler(
            dataset_names=dataset_names,
            difficulty=difficulty_scores,
            total_segments=total_segments,
            base_lr=base_lr,
            usage=kwargs.get("usage", 1.0),
        )
    if name == "linucb":
        return LinUCBScheduler(
            dataset_names=dataset_names,
            total_segments=total_segments,
            alpha=kwargs.get("alpha", 1.0),
            ctx_dim=kwargs.get("ctx_dim", 3),
            base_lr=base_lr,
            usage=kwargs.get("usage", 1.0),
        )
    if name == "thompson":
        return ThompsonScheduler(
            dataset_names=dataset_names,
            base_lr=base_lr,
            usage=kwargs.get("usage", 1.0),
        )
    if name == "pbt":
        return PBTScheduler(
            dataset_names=dataset_names,
            population_size=kwargs.get("population_size", 4),
            base_lr=base_lr,
            exploit_interval=kwargs.get("exploit_interval", 5),
            difficulty_scores=difficulty_scores,
        )
    if name == "bohb":
        return BOHBScheduler(
            dataset_names=dataset_names,
            num_configs=kwargs.get("num_configs", 8),
            max_budget=total_segments,
            base_lr=base_lr,
            difficulty_scores=difficulty_scores,
            eta=kwargs.get("eta", 3),
        )
    raise ValueError(f"Unknown scheduler: {name}")


__all__ = [
    "BaseScheduler",
    "SegmentMetrics",
    "UniformScheduler",
    "EasyToHardScheduler",
    "HardToEasyScheduler",
    "LinUCBScheduler",
    "ThompsonScheduler",
    "PBTScheduler",
    "BOHBScheduler",
    "get_scheduler",
]
