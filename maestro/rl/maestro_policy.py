from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, List, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal


@dataclass
class MaestroPolicyConfig:
    """Hyperparameters controlling the MAESTRO policy network."""

    d_phi: int = 64
    d_data: int = 64
    phi_hidden: Sequence[int] = field(default_factory=lambda: (128, 128))
    rho_hidden: Sequence[int] = field(default_factory=lambda: (128,))
    mix_hidden: Sequence[int] = field(default_factory=lambda: (128, 128))
    value_hidden: Sequence[int] = field(default_factory=lambda: (128, 128))
    lr_hidden: Sequence[int] = field(default_factory=lambda: (128, 128))
    usage_hidden: Sequence[int] = field(default_factory=lambda: (128, 128))
    eta_min: float = 5e-6
    eta_max: float = 2e-1
    count_emb_dim: int = 8
    max_groups: int = 6
    lr_std: float = 0.8
    usage_std: float = 0.9
    mix_logit_std: float = 1.0
    eps: float = 1e-8
    mix_entropy_coef: float = 1.0
    usage_entropy_coef: float = 1.0
    barrier_coef: float = 0.0
    # Encouraging edges: optional epsilon one-hot for w and two-point grid for u.
    corner_eps: float = 0.1
    usage_low: float = 0.2
    usage_high: float = 0.8


@dataclass
class MaestroAction:
    """Container for an action produced by the policy."""

    w: torch.Tensor
    eta: torch.Tensor
    u: torch.Tensor
    log_prob: torch.Tensor
    value: torch.Tensor
    mix_entropy: torch.Tensor
    usage_entropy: torch.Tensor


def mlp(in_dim: int, hidden: Iterable[int], out_dim: int, activation: nn.Module = nn.ReLU) -> nn.Sequential:
    layers: List[nn.Module] = []
    dims = [in_dim, *hidden, out_dim]
    for i in range(len(dims) - 2):
        layers.append(nn.Linear(dims[i], dims[i + 1]))
        layers.append(activation())
    layers.append(nn.Linear(dims[-2], dims[-1]))
    return nn.Sequential(*layers)


class MaestroPolicy(nn.Module):
    """
    Permutation-invariant MAESTRO teacher policy with mixture, LR, and usage heads.
    """

    def __init__(self, config: MaestroPolicyConfig | None = None) -> None:
        super().__init__()
        self.config = config or MaestroPolicyConfig()
        self.phi = mlp(8, self.config.phi_hidden, self.config.d_phi)
        self.rho = mlp(self.config.d_phi, self.config.rho_hidden, self.config.d_data)
        self.num_groups_emb = nn.Embedding(self.config.max_groups + 1, self.config.count_emb_dim)
        d_data_eff = self.config.d_data + self.config.count_emb_dim
        d_state = d_data_eff + 5 + 11
        self.mix_head = mlp(self.config.d_phi + d_state, self.config.mix_hidden, 1)
        self.lr_head = mlp(d_state, self.config.lr_hidden, 1)
        self.usage_head = mlp(d_state, self.config.usage_hidden, 1)
        self.value_head = mlp(d_state, self.config.value_hidden, 1)

    def _encode(self, g_model: torch.Tensor, g_progress: torch.Tensor, z_list: List[torch.Tensor]) -> Tuple[
        torch.Tensor, torch.Tensor, torch.Tensor
    ]:
        if len(z_list) == 0:
            raise ValueError("z_list must contain at least one dataset descriptor.")
        z_tensor = torch.stack(z_list, dim=0)
        phi_out = self.phi(z_tensor)
        h_mean = phi_out.mean(dim=0)
        g_data_deepset = self.rho(h_mean)
        n = phi_out.size(0)
        n_clamped = min(n, self.config.max_groups)
        count_emb = self.num_groups_emb(
            torch.tensor([n_clamped], device=z_tensor.device, dtype=torch.long)
        ).squeeze(0)
        g_data = torch.cat([g_data_deepset, count_emb], dim=-1)
        g_model = g_model.view(1, -1)
        g_progress = g_progress.view(1, -1)
        state = torch.cat([g_data.view(1, -1), g_model, g_progress], dim=-1).squeeze(0)
        return state, phi_out, g_data

    def _squash_01(self, raw: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(raw).clamp(self.config.eps, 1 - self.config.eps)

    def _inverse_squash_01(self, val: torch.Tensor) -> torch.Tensor:
        return torch.logit(val.clamp(self.config.eps, 1 - self.config.eps))

    def _squash_eta(self, raw_eta: torch.Tensor) -> torch.Tensor:
        return self.config.eta_min + (self.config.eta_max - self.config.eta_min) * self._squash_01(raw_eta)

    def _inverse_squash_eta(self, eta: torch.Tensor) -> torch.Tensor:
        scaled = (eta - self.config.eta_min) / max(self.config.eps, (self.config.eta_max - self.config.eta_min))
        return self._inverse_squash_01(scaled)

    def _action_params(
        self, g_model: torch.Tensor, g_progress: torch.Tensor, z_list: List[torch.Tensor]
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        state, phi_out, _ = self._encode(g_model, g_progress, z_list)
        n = phi_out.size(0)
        mix_logits = self.mix_head(torch.cat([phi_out, state.expand(n, -1)], dim=-1)).squeeze(-1)
        return state, phi_out, mix_logits

    def _usage_dist(self, state: torch.Tensor) -> Tuple[torch.Tensor, Normal]:
        raw_u_mu = self.usage_head(state).squeeze(-1)
        usage_scale = torch.full_like(raw_u_mu, self.config.usage_std)
        return raw_u_mu, Normal(raw_u_mu, usage_scale)

    def _continuous_usage_sample(self, raw_u: torch.Tensor, usage_dist: Normal) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        u = torch.sigmoid(raw_u)
        usage_log_prob = usage_dist.log_prob(raw_u).sum() - torch.log(u * (1 - u) + self.config.eps).sum()
        usage_entropy = usage_dist.entropy().mean()
        return u, usage_log_prob, usage_entropy

    def act(
        self,
        g_model: torch.Tensor,
        g_progress: torch.Tensor,
        z_list: List[torch.Tensor],
        usage_mode: str = "discrete",
    ) -> MaestroAction:
        state, phi_out, mix_logits = self._action_params(g_model, g_progress, z_list)
        n = phi_out.size(0)

        if n == 1:
            w = torch.ones(1, device=state.device)
            mix_log_prob = torch.zeros((), device=state.device)
            mix_entropy = torch.zeros((), device=state.device)
        else:
            # Base continuous sample.
            sigma_t = torch.full_like(mix_logits, self.config.mix_logit_std)
            eps = torch.randn_like(mix_logits)
            y = mix_logits + sigma_t * eps
            w_base = F.softmax(y, dim=-1)
            base_log_prob = Normal(mix_logits, sigma_t).log_prob(y).sum()
            jac = -torch.log(w_base + self.config.eps).sum()
            base_mix_log_prob = base_log_prob + jac
            base_ent = 0.5 * (1 + torch.log(2 * torch.pi * sigma_t**2)).sum()
            mix_entropy = base_ent + jac.detach()

            # Epsilon-corner: occasionally force a one-hot corner to explore extremes.
            use_corner = torch.rand((), device=state.device) < self.config.corner_eps
            if bool(use_corner.item()):
                corner_idx = torch.randint(0, n, (), device=state.device)
                w = torch.zeros_like(w_base)
                w[corner_idx] = 1.0
                mix_log_prob = torch.log(torch.tensor(self.config.corner_eps, device=state.device)) - torch.log(
                    torch.tensor(float(n), device=state.device)
                )
                mix_entropy = torch.tensor(0.0, device=state.device)
            else:
                w = w_base
                mix_log_prob = torch.log(torch.tensor(1.0 - self.config.corner_eps, device=state.device)) + base_mix_log_prob

        raw_eta_mu = self.lr_head(state).squeeze(-1)
        lr_scale = torch.full_like(raw_eta_mu, self.config.lr_std)
        lr_dist = Normal(raw_eta_mu, lr_scale)
        raw_eta = lr_dist.rsample()
        eta = self._squash_eta(raw_eta)
        eta_scaled = (eta - self.config.eta_min) / (self.config.eta_max - self.config.eta_min)
        eta_scaled = eta_scaled.clamp(self.config.eps, 1 - self.config.eps)
        lr_log_prob_raw = lr_dist.log_prob(raw_eta).sum()
        lr_log_prob = lr_log_prob_raw - torch.log(
            (self.config.eta_max - self.config.eta_min) * eta_scaled * (1 - eta_scaled) + self.config.eps
        )

        raw_u_mu, usage_dist = self._usage_dist(state)
        raw_u = usage_dist.rsample()
        if usage_mode == "continuous_sigmoid":
            u, usage_log_prob, usage_entropy = self._continuous_usage_sample(raw_u, usage_dist)
        else:
            p_usage = torch.sigmoid(raw_u).clamp(self.config.eps, 1 - self.config.eps)
            choice = torch.bernoulli(p_usage)
            u = torch.where(
                choice > 0.5,
                torch.tensor(self.config.usage_high, device=state.device),
                torch.tensor(self.config.usage_low, device=state.device),
            )
            usage_log_prob = torch.distributions.Bernoulli(probs=p_usage).log_prob(choice).sum()
            usage_entropy = torch.distributions.Bernoulli(probs=p_usage).entropy().mean()

        log_prob = mix_log_prob + lr_log_prob + usage_log_prob
        value = self.value_head(state).squeeze(-1)

        return MaestroAction(
            w=w.detach(),
            eta=eta.detach(),
            u=u.detach(),
            log_prob=log_prob.detach(),
            value=value.detach(),
            mix_entropy=mix_entropy.detach(),
            usage_entropy=usage_entropy.detach(),
        )

    def act_mean(
        self,
        g_model: torch.Tensor,
        g_progress: torch.Tensor,
        z_list: List[torch.Tensor],
        usage_mode: str = "discrete",
    ) -> MaestroAction:
        """
        Deterministic evaluation action using the policy mean.

        By default this keeps the action on the policy support for usage by
        snapping to the nearest of the two trained discrete usage values.
        """

        state, phi_out, mix_logits = self._action_params(g_model, g_progress, z_list)
        n = phi_out.size(0)

        if n == 1:
            w = torch.ones(1, device=state.device)
            mix_entropy = torch.zeros((), device=state.device)
        else:
            w = F.softmax(mix_logits, dim=-1)
            mix_entropy = -(w * torch.log(w + self.config.eps)).sum()

        raw_eta_mu = self.lr_head(state).squeeze(-1)
        eta = self._squash_eta(raw_eta_mu)

        raw_u_mu, usage_dist = self._usage_dist(state)
        if usage_mode == "continuous_sigmoid":
            u = torch.sigmoid(raw_u_mu)
            usage_entropy = usage_dist.entropy().mean()
        else:
            p_usage = torch.sigmoid(raw_u_mu).clamp(self.config.eps, 1 - self.config.eps)
            u = torch.where(
                p_usage >= 0.5,
                torch.tensor(self.config.usage_high, device=state.device),
                torch.tensor(self.config.usage_low, device=state.device),
            )
            usage_entropy = torch.distributions.Bernoulli(probs=p_usage).entropy().mean()
        value = self.value_head(state).squeeze(-1)

        return MaestroAction(
            w=w.detach(),
            eta=eta.detach(),
            u=u.detach(),
            log_prob=torch.zeros((), device=state.device),
            value=value.detach(),
            mix_entropy=mix_entropy.detach(),
            usage_entropy=usage_entropy.detach(),
        )

    def evaluate_actions(
        self,
        g_model: torch.Tensor,
        g_progress: torch.Tensor,
        z_list: List[torch.Tensor],
        action_w: torch.Tensor,
        action_eta: torch.Tensor,
        action_u: torch.Tensor,
        usage_mode: str = "discrete",
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        state, phi_out, _ = self._encode(g_model, g_progress, z_list)
        n = phi_out.size(0)
        mix_logits = self.mix_head(torch.cat([phi_out, state.expand(n, -1)], dim=-1)).squeeze(-1)

        if n == 1:
            mix_log_prob = torch.zeros((), device=state.device)
            mix_entropy = torch.zeros((), device=state.device)
        else:
            w = action_w.to(state.device)
            w = w / (w.sum() + self.config.eps)
            sigma_t = torch.full_like(mix_logits, self.config.mix_logit_std)
            base_dist = Normal(mix_logits, sigma_t)
            base_log_prob = base_dist.log_prob(torch.log(w + self.config.eps)).sum() - torch.log(w + self.config.eps).sum()
            base_ent = 0.5 * (1 + torch.log(2 * torch.pi * sigma_t**2)).sum()
            is_corner = bool(torch.max(w).item() > 0.95)
            if is_corner:
                mix_log_prob = torch.log(torch.tensor(self.config.corner_eps, device=state.device)) - torch.log(
                    torch.tensor(float(n), device=state.device)
                )
                mix_entropy = torch.tensor(0.0, device=state.device)
            else:
                mix_log_prob = torch.log(torch.tensor(1.0 - self.config.corner_eps, device=state.device)) + base_log_prob
                mix_entropy = base_ent - torch.log(w + self.config.eps).sum().detach()

        raw_eta_mu = self.lr_head(state).squeeze(-1)
        lr_scale = torch.full_like(raw_eta_mu, self.config.lr_std)
        lr_dist = Normal(raw_eta_mu, lr_scale)
        eta_raw = self._inverse_squash_eta(action_eta.to(state.device))
        lr_log_prob_raw = lr_dist.log_prob(eta_raw).sum()
        eta_scaled = (action_eta.to(state.device) - self.config.eta_min) / (
            self.config.eta_max - self.config.eta_min
        )
        eta_scaled = eta_scaled.clamp(self.config.eps, 1 - self.config.eps)
        forward_jac = (self.config.eta_max - self.config.eta_min) * eta_scaled * (1 - eta_scaled)
        lr_log_prob = lr_log_prob_raw - torch.log(forward_jac + self.config.eps)

        usage_mu, usage_dist = self._usage_dist(state)
        if usage_mode == "continuous_sigmoid":
            action_u = action_u.to(state.device)
            raw_u = self._inverse_squash_01(action_u)
            usage_log_prob = usage_dist.log_prob(raw_u).sum() - torch.log(action_u * (1 - action_u) + self.config.eps).sum()
            usage_entropy = usage_dist.entropy().mean()
        else:
            p_usage = torch.sigmoid(usage_mu).clamp(self.config.eps, 1 - self.config.eps)
            choice = (action_u.to(state.device) > (self.config.usage_high + self.config.usage_low) / 2.0).float()
            bern = torch.distributions.Bernoulli(probs=p_usage)
            usage_log_prob = bern.log_prob(choice).sum()
            usage_entropy = bern.entropy().mean()

        total_log_prob = mix_log_prob + lr_log_prob + usage_log_prob
        value = self.value_head(state).squeeze(-1)
        return total_log_prob, value, mix_entropy, usage_entropy

    def value(self, g_model: torch.Tensor, g_progress: torch.Tensor, z_list: List[torch.Tensor]) -> torch.Tensor:
        """Deterministically evaluate the critic for bootstrap targets."""
        state, _, _ = self._encode(g_model, g_progress, z_list)
        return self.value_head(state).squeeze(-1)
