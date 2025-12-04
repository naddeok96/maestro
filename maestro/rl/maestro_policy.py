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
    eta_min: float = 1e-5
    eta_max: float = 1e-1
    lr_std: float = 0.5
    usage_std: float = 0.3
    mix_logit_std: float = 0.3
    eps: float = 1e-8
    mix_entropy_coef: float = 1.0
    usage_entropy_coef: float = 1.0
    barrier_coef: float = 1e-3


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
        d_state = self.config.d_data + 6 + 11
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
        g_data = self.rho(h_mean)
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

    def act(self, g_model: torch.Tensor, g_progress: torch.Tensor, z_list: List[torch.Tensor]) -> MaestroAction:
        state, phi_out, _ = self._encode(g_model, g_progress, z_list)
        n = phi_out.size(0)
        mix_logits = self.mix_head(torch.cat([phi_out, state.expand(n, -1)], dim=-1)).squeeze(-1)

        if n == 1:
            w = torch.ones(1, device=state.device)
            mix_log_prob = torch.zeros((), device=state.device)
            mix_entropy = torch.zeros((), device=state.device)
        else:
            sigma_t = torch.full_like(mix_logits, self.config.mix_logit_std)
            eps = torch.randn_like(mix_logits)
            y = mix_logits + sigma_t * eps
            w = F.softmax(y, dim=-1)
            base_log_prob = Normal(mix_logits, sigma_t).log_prob(y).sum()
            jac = -torch.log(w + self.config.eps).sum()
            mix_log_prob = base_log_prob + jac
            # entropy approximation: entropy of base normal minus expected log-det
            base_ent = 0.5 * (1 + torch.log(2 * torch.pi * sigma_t**2)).sum()
            mix_entropy = base_ent + jac.detach()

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

        raw_u_mu = self.usage_head(state).squeeze(-1)
        usage_scale = torch.full_like(raw_u_mu, self.config.usage_std)
        usage_dist = Normal(raw_u_mu, usage_scale)
        raw_u = usage_dist.rsample()
        u = self._squash_01(raw_u)
        usage_log_prob = usage_dist.log_prob(raw_u).sum() - torch.log(u * (1 - u) + self.config.eps)
        usage_entropy = usage_dist.entropy().mean()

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

    def evaluate_actions(
        self,
        g_model: torch.Tensor,
        g_progress: torch.Tensor,
        z_list: List[torch.Tensor],
        action_w: torch.Tensor,
        action_eta: torch.Tensor,
        action_u: torch.Tensor,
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
            y = torch.log(w + self.config.eps)
            sigma_t = torch.full_like(mix_logits, self.config.mix_logit_std)
            base_dist = Normal(mix_logits, sigma_t)
            mix_log_prob = base_dist.log_prob(y).sum() - torch.log(w + self.config.eps).sum()
            base_ent = 0.5 * (1 + torch.log(2 * torch.pi * sigma_t**2)).sum()
            mix_entropy = base_ent - torch.log(w + self.config.eps).sum().detach()

        raw_eta = self.lr_head(state).squeeze(-1)
        lr_scale = torch.full_like(raw_eta, self.config.lr_std)
        lr_dist = Normal(raw_eta, lr_scale)
        eta_raw = self._inverse_squash_eta(action_eta.to(state.device))
        lr_log_prob_raw = lr_dist.log_prob(eta_raw).sum()
        eta_scaled = (action_eta.to(state.device) - self.config.eta_min) / (
            self.config.eta_max - self.config.eta_min
        )
        eta_scaled = eta_scaled.clamp(self.config.eps, 1 - self.config.eps)
        forward_jac = (self.config.eta_max - self.config.eta_min) * eta_scaled * (1 - eta_scaled)
        lr_log_prob = lr_log_prob_raw - torch.log(forward_jac + self.config.eps)

        usage_mu = self.usage_head(state).squeeze(-1)
        usage_scale = torch.full_like(usage_mu, self.config.usage_std)
        usage_dist = Normal(usage_mu, usage_scale)
        u = action_u.to(state.device).clamp(min=self.config.eps, max=1 - self.config.eps)
        raw_u = self._inverse_squash_01(u)
        usage_log_prob = usage_dist.log_prob(raw_u).sum() - torch.log(u * (1 - u) + self.config.eps)
        usage_entropy = usage_dist.entropy().mean()

        total_log_prob = mix_log_prob + lr_log_prob + usage_log_prob
        value = self.value_head(state).squeeze(-1)
        return total_log_prob, value, mix_entropy, usage_entropy

    def value(self, g_model: torch.Tensor, g_progress: torch.Tensor, z_list: List[torch.Tensor]) -> torch.Tensor:
        """Deterministically evaluate the critic for bootstrap targets."""
        state, _, _ = self._encode(g_model, g_progress, z_list)
        return self.value_head(state).squeeze(-1)
