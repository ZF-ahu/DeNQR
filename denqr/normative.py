"""DeNQR: Deconfounded Normative Quantile Regression (PICNN + Semi-Dual OT).

Implements:
  1. OLS joint estimation of additive site offsets and demographic effects under the
     weighted sum-to-zero constraint (sum_s n_s * gamma_s = 0).
  2. Two-layer Softplus Partially Input Convex Neural Network (PICNN) potentials with
     conditional diagonal quadratic curvature (floor = 0.02, strictly convex in latent u).
  3. Semi-dual optimal transport objective solved with inner L-BFGS and outer AdamW.
  4. Exact algebraic inference-only quantile map (FrozenQuantileMap) validated against autograd.
  5. Continuity-corrected empirical-CDF z-scoring (K = 4,096 antithetic Gaussian draws).
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from scipy.special import ndtri
import torch
from torch import nn
from torch.nn import functional as F


def _as_f64(x) -> torch.Tensor:
    return torch.as_tensor(np.asarray(x), dtype=torch.float64)


def fit_site_offsets(
    meta_fit: pd.DataFrame,
    y_fit: np.ndarray,
    sites: Iterable[str] | None = None,
) -> dict[str, np.ndarray]:
    """Estimate biological-preserving site intercepts via OLS with sum_s n_s * gamma_s = 0.

    Model: y ~ [1, age_z, age_z^2, age_z^3, sex_c, age_z*sex_c] + S_centered @ gamma[:-1]
    where the final site offset satisfies sum_s n_s * gamma_s = 0.
    """
    site_list = tuple(sorted(meta_fit["site"].astype(str).unique())) if sites is None else tuple(sites)
    age = meta_fit["age"].to_numpy(dtype=np.float64)
    sex = (meta_fit["sex"].astype(str).str.upper() == "M").to_numpy(dtype=np.float64)
    age_z = (age - age.mean()) / max(float(age.std(ddof=0)), 1e-6)
    sex_c = sex - sex.mean()
    bio = np.column_stack(
        [
            np.ones(len(age), dtype=np.float64),
            age_z,
            age_z ** 2 - np.mean(age_z ** 2),
            age_z ** 3 - np.mean(age_z ** 3),
            sex_c,
            age_z * sex_c - np.mean(age_z * sex_c),
        ]
    )

    site_arr = meta_fit["site"].astype(str).to_numpy()
    counts = np.array([(site_arr == s).sum() for s in site_list], dtype=np.float64)
    if len(site_list) == 1:
        return {site_list[0]: np.zeros(y_fit.shape[1], dtype=np.float64)}
    if np.any(counts <= 0):
        raise ValueError(f"Empty site in training split: {dict(zip(site_list, counts))}")

    s_mat = np.zeros((len(age), len(site_list) - 1), dtype=np.float64)
    for j, s in enumerate(site_list[:-1]):
        s_mat[:, j] = (site_arr == s).astype(np.float64) - (counts[j] / counts[-1]) * (
            site_arr == site_list[-1]
        ).astype(np.float64)

    design = np.column_stack([bio, s_mat])
    coef, _, _, _ = np.linalg.lstsq(design, y_fit, rcond=None)
    gamma_head = coef[bio.shape[1] :, :]
    gamma_last = -np.sum((counts[:-1, None] / counts[-1]) * gamma_head, axis=0, keepdims=True)
    gammas = np.vstack([gamma_head, gamma_last])
    return {s: gammas[i].copy() for i, s in enumerate(site_list)}


def apply_site_offsets(meta: pd.DataFrame, y: np.ndarray, offsets: dict[str, np.ndarray]) -> np.ndarray:
    """Subtract known site intercepts; unseen external sites receive zero shift."""
    out = np.asarray(y, dtype=np.float64).copy()
    site_arr = meta["site"].astype(str).to_numpy()
    for s, gamma in offsets.items():
        mask = site_arr == s
        if mask.any():
            out[mask] -= gamma
    return out


class PICNNPotential(nn.Module):
    """Two-layer Partially Input Convex Neural Network (PICNN) with positive quadratic ridge."""

    def __init__(self, dimension: int, conditions: int = 2, width: int = 48):
        super().__init__()
        self.condition = nn.Linear(conditions, width)
        self.input_gate = nn.Linear(width, 2 * dimension)
        self.input_first = nn.Linear(dimension, width, bias=False)
        self.input_second = nn.Linear(dimension, width, bias=False)
        self.hidden_gate = nn.Linear(width, width)
        self.biases = nn.Linear(width, 2 * width)
        self.positive_hidden = nn.Parameter(torch.full((width, width), -3.0))
        self.positive_output = nn.Parameter(torch.full((width,), -4.0))
        self.location = nn.Linear(width, dimension)
        self.log_ridge = nn.Parameter(torch.tensor(0.0))
        nn.init.zeros_(self.location.weight)
        nn.init.zeros_(self.location.bias)

    def forward(self, u: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        h = F.elu(self.condition(c))
        gate_first, gate_second = (1.0 + self.input_gate(h)).chunk(2, dim=1)
        bias_first, bias_second = self.biases(h).chunk(2, dim=1)
        first = F.softplus(self.input_first(u * gate_first) + bias_first)
        hidden = F.linear(first * F.softplus(self.hidden_gate(h)), F.softplus(self.positive_hidden))
        second = F.softplus(hidden + self.input_second(u * gate_second) + bias_second)
        return (
            second @ F.softplus(self.positive_output)
            + (u * self.location(h)).sum(dim=1)
            + 0.5 * (0.02 + self.log_ridge.exp()) * u.square().sum(dim=1)
        )


class ConditionalDiagonalPotential(PICNNPotential):
    """Primary DeNQR potential with condition-dependent diagonal quadratic scaling."""

    FLOOR = 0.02

    def __init__(self, dimension: int, conditions: int = 2, width: int = 48):
        super().__init__(dimension, conditions, width)
        del self.log_ridge
        self.quadratic_head = nn.Linear(width, dimension)
        nn.init.zeros_(self.quadratic_head.weight)
        nn.init.constant_(self.quadratic_head.bias, math.log(math.expm1(1.0)))

    def forward(self, u: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        h = F.elu(self.condition(c))
        gate_first, gate_second = (1.0 + self.input_gate(h)).chunk(2, dim=1)
        bias_first, bias_second = self.biases(h).chunk(2, dim=1)
        first = F.softplus(self.input_first(u * gate_first) + bias_first)
        hidden = F.linear(first * F.softplus(self.hidden_gate(h)), F.softplus(self.positive_hidden))
        second = F.softplus(hidden + self.input_second(u * gate_second) + bias_second)
        diagonal = self.FLOOR + F.softplus(self.quadratic_head(h))
        return (
            second @ F.softplus(self.positive_output)
            + (u * self.location(h)).sum(dim=1)
            + 0.5 * (diagonal * u.square()).sum(dim=1)
        )


def quantile_map(model: nn.Module, u: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    """Evaluate conditional quantile map grad_u phi(u, c)."""
    with torch.enable_grad():
        uu = u.detach().clone().requires_grad_(True)
        return torch.autograd.grad(model(uu, c).sum(), uu)[0].detach()


def invert_potential(
    model: nn.Module, x: torch.Tensor, c: torch.Tensor, steps: int = 35
) -> tuple[torch.Tensor, torch.Tensor]:
    """Solve convex conjugate argmin_u [phi(u, c) - <u, x>] via L-BFGS."""
    u = x.detach().clone().requires_grad_(True)
    opt = torch.optim.LBFGS(
        [u],
        lr=1.0,
        max_iter=steps,
        max_eval=steps * 2,
        tolerance_grad=1e-8,
        tolerance_change=1e-12,
        line_search_fn="strong_wolfe",
        history_size=20,
    )

    def closure():
        opt.zero_grad(set_to_none=True)
        loss = (model(u, c) - (u * x).sum(dim=1)).sum()
        u.grad = torch.autograd.grad(loss, u)[0]
        return loss

    with torch.enable_grad():
        opt.step(closure)
    result = u.detach()
    residual = torch.linalg.vector_norm(quantile_map(model, result, c) - x, dim=1)
    if not torch.isfinite(result).all() or not torch.isfinite(residual).all():
        raise RuntimeError("Non-finite conjugate solution in L-BFGS inversion.")
    return result, residual


def dual_loss(
    model: nn.Module, y: torch.Tensor, c: torch.Tensor, reference: torch.Tensor, steps: int = 35
) -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetrized semi-dual OT loss (antithetic reference draws + Danskin theorem)."""
    u, residual = invert_potential(model, y, c, steps=steps)
    ref_term = 0.5 * (model(reference, c) + model(-reference, c))
    conjugate = (u * y).sum(dim=1) - model(u, c)
    return (ref_term + conjugate).mean() / y.shape[1], residual


def _softplus_derivative(val: torch.Tensor) -> torch.Tensor:
    return torch.where(val > 20.0, torch.ones_like(val), torch.sigmoid(val))


class FrozenQuantileMap:
    """Exact algebraic PICNN gradient grad_u phi(u, c) for fast inference without autograd."""

    def __init__(self, model: nn.Module, reverse_whiten: np.ndarray, conditions: np.ndarray):
        self.model = model
        self.c = _as_f64(conditions)
        self.reverse = _as_f64(reverse_whiten)
        with torch.no_grad():
            h = F.elu(model.condition(self.c))
            self.g1, self.g2 = (1.0 + model.input_gate(h)).chunk(2, dim=1)
            self.b1, self.b2 = model.biases(h).chunk(2, dim=1)
            self.hidden_gate = F.softplus(model.hidden_gate(h))
            self.location = model.location(h)
            self.positive_hidden = F.softplus(model.positive_hidden).detach()
            self.positive_output = F.softplus(model.positive_output).detach()
            self.w1 = model.input_first.weight.detach()
            self.w2 = model.input_second.weight.detach()
            if hasattr(model, "quadratic_head"):
                self.diagonal = 0.02 + F.softplus(model.quadratic_head(h))
            else:
                self.diagonal = (0.02 + model.log_ridge.exp()).expand(len(h), self.w1.shape[1])

    @torch.no_grad()
    def quantile(self, reference: torch.Tensor, indices: np.ndarray) -> torch.Tensor:
        """Return (batch, draws, whitened_dim) conditional quantile samples."""
        u = reference[None]
        g1, g2 = self.g1[indices, None], self.g2[indices, None]
        first_in = F.linear(u * g1, self.w1) + self.b1[indices, None]
        first = F.softplus(first_in)
        second_in = (
            F.linear(first * self.hidden_gate[indices, None], self.positive_hidden)
            + F.linear(u * g2, self.w2)
            + self.b2[indices, None]
        )
        second_grad = _softplus_derivative(second_in) * self.positive_output
        first_grad = (second_grad @ self.positive_hidden) * self.hidden_gate[indices, None]
        first_grad = first_grad * _softplus_derivative(first_in)
        return (
            F.linear(first_grad, self.w1.T) * g1
            + F.linear(second_grad, self.w2.T) * g2
            + self.location[indices, None]
            + u * self.diagonal[indices, None]
        )

    def validate(self, seed: int = 20261109) -> float:
        """Verify algebraic gradient agrees with PyTorch autograd to machine precision."""
        rng = np.random.default_rng(seed)
        selected = np.arange(min(3, len(self.c)))
        max_err = 0.0
        for mag in (1.0, 25.0):
            u = _as_f64(rng.standard_normal((32, self.w1.shape[1])) * mag)
            fast = self.quantile(u, selected)
            for j, idx in enumerate(selected):
                slow = quantile_map(self.model, u, self.c[idx].expand(len(u), -1))
                torch.testing.assert_close(fast[j], slow, rtol=1e-10, atol=1e-10)
                max_err = max(max_err, float((fast[j] - slow).abs().max()))
        return max_err


def conformal_threshold(scores: np.ndarray, alpha: float = 0.05) -> float:
    k = math.ceil((len(scores) + 1) * (1.0 - alpha))
    return float(np.sort(scores)[k - 1]) if k <= len(scores) else float("inf")


def conformal_p(scores: np.ndarray, query: np.ndarray) -> np.ndarray:
    ordered = np.sort(scores)
    return (1.0 + len(ordered) - np.searchsorted(ordered, query, side="left")) / (len(ordered) + 1.0)


def empirical_crps(samples: np.ndarray, observation: np.ndarray) -> np.ndarray:
    """Empirical CRPS for samples shaped (..., n_draws, n_features)."""
    n = samples.shape[-2]
    coeff = (2 * np.arange(1, n + 1) - n - 1) / (n ** 2)
    shape = (1,) * (samples.ndim - 2) + (n, 1)
    return np.abs(samples - np.expand_dims(observation, -2)).mean(axis=-2) - (
        np.sort(samples, axis=-2) * coeff.reshape(shape)
    ).sum(axis=-2)


class DeNQRModel:
    """High-level Deconfounded Normative Quantile Regression (DeNQR) wrapper."""

    def __init__(
        self,
        width: int = 48,
        epochs: int = 35,
        batch_size: int = 48,
        inner_steps: int = 35,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        seed: int = 20261105,
        reference_seed: int = 20261107,
        architecture: str = "conditional_diagonal",
    ):
        self.width = width
        self.epochs = epochs
        self.batch_size = batch_size
        self.inner_steps = inner_steps
        self.lr = lr
        self.weight_decay = weight_decay
        self.seed = seed
        self.reference_seed = reference_seed
        self.architecture = architecture
        self.model: nn.Module | None = None
        self.site_offsets: dict[str, np.ndarray] = {}
        self.transform: dict = {}
        self.calibration_radii: np.ndarray | None = None

    @staticmethod
    def _encode_age_sex(meta: pd.DataFrame, age_mean: float, age_scale: float) -> np.ndarray:
        age_z = (meta["age"].to_numpy(dtype=np.float64) - age_mean) / max(age_scale, 1e-6)
        sex = (meta["sex"].astype(str).str.upper() == "M").to_numpy(dtype=np.float64)
        return np.column_stack([age_z, sex])

    def fit(
        self,
        meta_fit: pd.DataFrame,
        y_fit: np.ndarray,
        meta_cal: pd.DataFrame | None = None,
        y_cal: np.ndarray | None = None,
        deconfound_sites: bool = True,
    ) -> "DeNQRModel":
        """Fit biological-preserving site offsets, whitening transform, and PICNN potential."""
        torch.set_default_dtype(torch.float64)
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)

        y_work = np.asarray(y_fit, dtype=np.float64).copy()
        if deconfound_sites and "site" in meta_fit.columns:
            self.site_offsets = fit_site_offsets(meta_fit, y_work)
            y_work = apply_site_offsets(meta_fit, y_work, self.site_offsets)
        else:
            self.site_offsets = {}

        age_mean = float(meta_fit["age"].mean())
        age_scale = float(meta_fit["age"].std(ddof=0))
        cond = self._encode_age_sex(meta_fit, age_mean, age_scale)

        mean = y_work.mean(axis=0)
        scale = np.maximum(y_work.std(axis=0), 1e-8)
        std_y = (y_work - mean) / scale
        eigvals, eigvecs = np.linalg.eigh(std_y.T @ std_y / len(std_y))
        roots = np.sqrt(np.maximum(eigvals, 0.1))
        forward = (eigvecs / roots) @ eigvecs.T
        reverse = (eigvecs * roots) @ eigvecs.T
        x_white = std_y @ forward

        self.transform = {
            "age_mean": age_mean,
            "age_scale": age_scale,
            "mean": mean,
            "scale": scale,
            "forward": forward,
            "reverse": reverse,
            "dim": int(y_work.shape[1]),
        }

        d = y_work.shape[1]
        if self.architecture == "conditional_diagonal":
            self.model = ConditionalDiagonalPotential(d, conditions=2, width=self.width).double()
        else:
            self.model = PICNNPotential(d, conditions=2, width=self.width).double()

        opt = torch.optim.AdamW(self.model.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        n = len(x_white)
        for _ in range(self.epochs):
            order = rng.permutation(n)
            for start in range(0, n, self.batch_size):
                idx = order[start : start + self.batch_size]
                yb = _as_f64(x_white[idx])
                cb = _as_f64(cond[idx])
                ref = _as_f64(rng.standard_normal(yb.shape))
                opt.zero_grad(set_to_none=True)
                loss, _ = dual_loss(self.model, yb, cb, ref, steps=self.inner_steps)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 5.0)
                opt.step()

        self.model.eval()
        if meta_cal is not None and y_cal is not None:
            y_cal_adj = apply_site_offsets(meta_cal, y_cal, self.site_offsets)
            c_cal = self._encode_age_sex(meta_cal, age_mean, age_scale)
            x_cal = ((y_cal_adj - mean) / scale) @ forward
            u_cal, _ = invert_potential(self.model, _as_f64(x_cal), _as_f64(c_cal), steps=100)
            self.calibration_radii = np.linalg.norm(u_cal.numpy(), axis=1)
        return self

    def score_z(
        self,
        meta: pd.DataFrame,
        y: np.ndarray,
        draws: int = 4096,
        chunk: int = 16,
        apply_known_site_offsets: bool = True,
    ) -> np.ndarray:
        """Compute marginal normative z-scores via FrozenQuantileMap empirical CDF (K = 4,096 default)."""
        assert self.model is not None
        torch.set_default_dtype(torch.float64)
        y_arr = np.asarray(y, dtype=np.float64)
        if apply_known_site_offsets and "site" in meta.columns and self.site_offsets:
            y_arr = apply_site_offsets(meta, y_arr, self.site_offsets)

        t = self.transform
        cond = self._encode_age_sex(meta, t["age_mean"], t["age_scale"])
        engine = FrozenQuantileMap(self.model, t["reverse"], cond)
        d = t["dim"]
        rng = np.random.default_rng(self.reference_seed)
        if draws % 2 == 0:
            half = rng.standard_normal((draws // 2, d))
            ref = _as_f64(np.vstack([half, -half]))
        else:
            ref = _as_f64(rng.standard_normal((draws, d)))
        obs_std = (y_arr - t["mean"]) / t["scale"]

        z_out = np.empty_like(obs_std, dtype=np.float64)
        for start in range(0, len(meta), chunk):
            idx = np.arange(start, min(start + chunk, len(meta)))
            samples = (engine.quantile(ref, idx) @ engine.reverse).numpy()
            p = ((samples <= obs_std[idx, None, :]).sum(axis=1) + 0.5) / (draws + 1.0)
            z_out[idx] = ndtri(p)
        return z_out

    def save(self, out_dir: str | Path) -> None:
        assert self.model is not None
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        torch.save(self.model.state_dict(), out / "best_state.pt")
        spec = {
            "width": self.width,
            "epochs": self.epochs,
            "seed": self.seed,
            "reference_seed": self.reference_seed,
            "architecture": self.architecture,
            "site_offsets": {k: v.tolist() for k, v in self.site_offsets.items()},
            "transform": {
                k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in self.transform.items()
            },
        }
        (out / "model.json").write_text(json.dumps(spec, indent=2), encoding="utf-8")
        if self.calibration_radii is not None:
            np.save(out / "calibration.npy", self.calibration_radii)
