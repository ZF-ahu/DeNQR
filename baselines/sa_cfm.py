"""Structure-Aware Transformer Flow Matching (SA-CFM) baseline for EEG microstate normative modeling."""
from __future__ import annotations

from typing import Callable, Optional

import numpy as np
import torch
import torch.nn as nn


class MicrostateTransformerFlow(nn.Module):
    """Transformer-based Conditional Flow Matching baseline on 27D EEG microstate features."""

    def __init__(
        self,
        embed_dim: int = 64,
        num_heads: int = 4,
        num_layers: int = 3,
        dropout: float = 0.1,
        cond_dim: int = 1,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.feature_dim = 27  # 4 x 6 map-specific + 3 global

        self.proj_A = nn.Linear(6, embed_dim)
        self.proj_B = nn.Linear(6, embed_dim)
        self.proj_C = nn.Linear(6, embed_dim)
        self.proj_D = nn.Linear(6, embed_dim)
        self.proj_Global = nn.Linear(3, embed_dim)

        self.identity_emb_A = nn.Parameter(torch.randn(1, 1, embed_dim) * 0.02)
        self.identity_emb_B = nn.Parameter(torch.randn(1, 1, embed_dim) * 0.02)
        self.identity_emb_C = nn.Parameter(torch.randn(1, 1, embed_dim) * 0.02)
        self.identity_emb_D = nn.Parameter(torch.randn(1, 1, embed_dim) * 0.02)
        self.identity_emb_Global = nn.Parameter(torch.randn(1, 1, embed_dim) * 0.02)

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
            nn.Linear(embed_dim * 5, embed_dim * 2),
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
        freqs = torch.exp(torch.arange(half, device=t.device, dtype=t.dtype) * (-np.log(10000.0) / (half - 1)))
        angles = t * freqs.unsqueeze(0)
        emb = torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)
        if self.embed_dim % 2 == 1:
            emb = nn.functional.pad(emb, (0, 1))
        return emb

    @staticmethod
    def _tokenize(x: torch.Tensor) -> dict[str, torch.Tensor]:
        return {
            "A": torch.cat([x[:, 0:3], x[:, 12:15]], dim=1),
            "B": torch.cat([x[:, 3:6], x[:, 15:18]], dim=1),
            "C": torch.cat([x[:, 6:9], x[:, 18:21]], dim=1),
            "D": torch.cat([x[:, 9:12], x[:, 21:24]], dim=1),
            "Global": x[:, 24:27],
        }

    def forward(self, x: torch.Tensor, t: torch.Tensor, cond: Optional[torch.Tensor] = None) -> torch.Tensor:
        tokens = self._tokenize(x)
        embs = [
            self.proj_A(tokens["A"]).unsqueeze(1) + self.identity_emb_A,
            self.proj_B(tokens["B"]).unsqueeze(1) + self.identity_emb_B,
            self.proj_C(tokens["C"]).unsqueeze(1) + self.identity_emb_C,
            self.proj_D(tokens["D"]).unsqueeze(1) + self.identity_emb_D,
            self.proj_Global(tokens["Global"]).unsqueeze(1) + self.identity_emb_Global,
        ]
        mod = self.time_mlp(self._time_embedding(t))
        if cond is not None:
            mod = mod + self.cond_mlp(cond)
        seq = torch.cat(embs, dim=1) + mod.unsqueeze(1)
        out = self.output_norm(self.transformer(seq))
        return self.output_proj(out.reshape(x.shape[0], -1))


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
