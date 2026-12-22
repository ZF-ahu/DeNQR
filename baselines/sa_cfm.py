"""Structure-Aware Transformer Flow Matching (SA-CFM) normative baseline on matched 128D and 24D features.

Evaluated alongside DeNQR in Table II and Fig. 4 using the exact same 128D neurophysiological
features (8 physiological band/modality tokens: 4 power bands x 17 channels + 4 wPLI bands x 15
region pairs) and 24D frozen CBraMod latent features (4 tokens x 6 PCs), conditioned on age and sex
with 50-step RK4 backward ODE integration.
"""
from __future__ import annotations

from typing import Callable, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn


def default_128d_token_slices() -> list[list[int]]:
    """Return 8 physiological tokens for canonical 128D features (4 x 17 power + 4 x 15 wPLI)."""
    # Canonical psd68 ordering is [ch0_delta, ch0_theta, ch0_alpha, ch0_beta, ch1_delta, ...]
    power_tokens = [[4 * ch + b for ch in range(17)] for b in range(4)]
    # Canonical wpli60 ordering is 4 bands x 15 region pairs starting at index 68
    wpli_tokens = [list(range(68 + 15 * b, 68 + 15 * (b + 1))) for b in range(4)]
    return power_tokens + wpli_tokens


def default_24d_token_slices() -> list[list[int]]:
    """Return 4 tokens (6 components each) for 24D frozen CBraMod PCA features."""
    return [list(range(0, 6)), list(range(6, 12)), list(range(12, 18)), list(range(18, 24))]


class StructuredTokenFlow(nn.Module):
    """Transformer-based optimal-transport conditional flow matching (SA-CFM) on structured EEG tokens."""

    def __init__(
        self,
        token_slices: Sequence[Sequence[int]],
        embed_dim: int = 64,
        num_heads: int = 4,
        num_layers: int = 3,
        dropout: float = 0.1,
        cond_dim: int = 2,
    ):
        super().__init__()
        self.token_slices = [list(sl) for sl in token_slices]
        self.feature_dim = sum(len(sl) for sl in self.token_slices)
        self.embed_dim = embed_dim
        self.n_tokens = len(self.token_slices)

        self.projs = nn.ModuleList([nn.Linear(len(sl), embed_dim) for sl in self.token_slices])
        self.id_embs = nn.ParameterList(
            [nn.Parameter(torch.randn(1, 1, embed_dim) * 0.02) for _ in self.token_slices]
        )

        self.time_mlp = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 2),
            nn.SiLU(),
            nn.Linear(embed_dim * 2, embed_dim),
        )
        self.cond_mlp = nn.Sequential(
            nn.Linear(cond_dim, embed_dim),
            nn.SiLU(),
            nn.Linear(embed_dim, embed_dim),
        )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=embed_dim * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.output_norm = nn.LayerNorm(embed_dim)
        self.output_proj = nn.Sequential(
            nn.Linear(embed_dim * self.n_tokens, embed_dim * 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim * 2, self.feature_dim),
        )
        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def _time_embedding(self, t: torch.Tensor) -> torch.Tensor:
        half = self.embed_dim // 2
        freqs = torch.exp(torch.arange(half, device=t.device, dtype=t.dtype) * (-np.log(10000.0) / max(half - 1, 1)))
        angles = t * freqs.unsqueeze(0)
        emb = torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)
        if self.embed_dim % 2 == 1:
            emb = nn.functional.pad(emb, (0, 1))
        return emb

    def forward(self, x: torch.Tensor, t: torch.Tensor, cond: Optional[torch.Tensor] = None) -> torch.Tensor:
        mod = self.time_mlp(self._time_embedding(t))
        if cond is not None:
            mod = mod + self.cond_mlp(cond)
        mod = mod.unsqueeze(1)
        seq = torch.cat(
            [self.projs[i](x[:, sl]).unsqueeze(1) + self.id_embs[i] + mod for i, sl in enumerate(self.token_slices)],
            dim=1,
        )
        out = self.output_norm(self.transformer(seq)).reshape(x.shape[0], -1)
        return self.output_proj(out)


def build_sa_cfm_128d(**kwargs) -> StructuredTokenFlow:
    """Build the 128D neurophysiological SA-CFM normative baseline (8 tokens, age+sex conditioned)."""
    return StructuredTokenFlow(default_128d_token_slices(), **kwargs)


def build_sa_cfm_24d(**kwargs) -> StructuredTokenFlow:
    """Build the 24D latent SA-CFM normative baseline (4 tokens, age+sex conditioned)."""
    return StructuredTokenFlow(default_24d_token_slices(), **kwargs)


class OTCFMLoss(nn.Module):
    """Optimal-transport conditional flow matching MSE velocity loss."""

    def __init__(self):
        super().__init__()
        self.mse = nn.MSELoss()

    def forward(self, model: nn.Module, x1: torch.Tensor, cond: Optional[torch.Tensor] = None) -> torch.Tensor:
        x0 = torch.randn_like(x1)
        t = torch.rand(x1.shape[0], 1, device=x1.device, dtype=x1.dtype)
        x_t = (1.0 - t) * x0 + t * x1
        v_pred = model(x_t, t, cond)
        return self.mse(v_pred, x1 - x0)


@torch.no_grad()
def reverse_integrate_ode(
    vel_fn: Callable[[torch.Tensor, torch.Tensor, Optional[torch.Tensor]], torch.Tensor],
    x_obs: torch.Tensor,
    cond: Optional[torch.Tensor] = None,
    num_steps: int = 50,
) -> torch.Tensor:
    """Deterministic RK4 backward integration from t=1 (observed) to t=0 (normative latent z)."""
    dt = -1.0 / num_steps
    x = x_obs.clone()
    batch = x.shape[0]
    for step in range(num_steps):
        t0 = 1.0 + step * dt
        t_cur = torch.full((batch, 1), t0, device=x.device, dtype=x.dtype)
        t_mid = torch.full((batch, 1), t0 + 0.5 * dt, device=x.device, dtype=x.dtype)
        t_end = torch.full((batch, 1), t0 + dt, device=x.device, dtype=x.dtype)
        k1 = vel_fn(x, t_cur, cond)
        k2 = vel_fn(x + 0.5 * dt * k1, t_mid, cond)
        k3 = vel_fn(x + 0.5 * dt * k2, t_mid, cond)
        k4 = vel_fn(x + dt * k3, t_end, cond)
        x = x + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    return x
