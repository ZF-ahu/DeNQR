"""Publication statistical inference: subject-level permutation tests, BH-FDR, and ANCOVA."""
from __future__ import annotations

import numpy as np
from scipy.stats import t as student_t


def sign_flip_permutation_p(diff: np.ndarray, n_flips: int = 50000, seed: int = 20261127) -> float:
    """Two-sided paired subject-level sign-flip permutation test."""
    diff = np.asarray(diff, dtype=np.float64)
    observed = abs(float(diff.mean()))
    if observed <= 1e-15:
        return 1.0
    rng = np.random.default_rng(seed)
    extreme = 0
    batch = min(5000, n_flips)
    done = 0
    while done < n_flips:
        cur = min(batch, n_flips - done)
        signs = rng.choice((-1.0, 1.0), size=(cur, len(diff)))
        extreme += int(np.count_nonzero(np.abs((signs @ diff) / len(diff)) >= observed - 1e-12))
        done += cur
    return float((1 + extreme) / (n_flips + 1))


def benjamini_hochberg(pvalues: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg false discovery rate (FDR) adjusted q-values."""
    p = np.asarray(pvalues, dtype=np.float64)
    m = len(p)
    order = np.argsort(p)
    q = np.empty(m, dtype=np.float64)
    q[order] = np.clip(
        np.minimum.accumulate((p[order] * m / np.arange(1, m + 1))[::-1])[::-1],
        0.0,
        1.0,
    )
    return q


def cohens_d(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    if len(a) < 2 or len(b) < 2:
        return float("nan")
    sp = np.sqrt(((len(a) - 1) * np.var(a, ddof=1) + (len(b) - 1) * np.var(b, ddof=1)) / (len(a) + len(b) - 2))
    return float((np.mean(a) - np.mean(b)) / sp) if sp > 0 else 0.0


def hedges_g(x0: np.ndarray, x1: np.ndarray) -> float:
    """Small-sample bias-corrected Hedges' g (x1 - x0)."""
    x0 = np.asarray(x0, dtype=np.float64)
    x1 = np.asarray(x1, dtype=np.float64)
    x0, x1 = x0[np.isfinite(x0)], x1[np.isfinite(x1)]
    n0, n1 = len(x0), len(x1)
    if n0 < 2 or n1 < 2:
        return float("nan")
    sp = np.sqrt(((n0 - 1) * np.var(x0, ddof=1) + (n1 - 1) * np.var(x1, ddof=1)) / (n0 + n1 - 2))
    if sp <= 1e-12:
        return 0.0
    j = 1.0 - 3.0 / (4.0 * (n0 + n1) - 9.0)
    return float(((np.mean(x1) - np.mean(x0)) / sp) * j)


def hc3_ols_group_effect(y_mat: np.ndarray, group: np.ndarray, cov: np.ndarray):
    """Heteroskedasticity-robust (HC3) OLS group effect size d_adj, p-values, and BH-FDR q-values."""
    X = np.column_stack([np.ones(len(group)), group, cov])
    n, p = X.shape
    inv = np.linalg.inv(X.T @ X)
    proj = inv @ X.T
    beta = proj @ y_mat
    res = y_mat - X @ beta
    lev = np.sum(X * (X @ inv), axis=1)
    w = proj[1] / (1.0 - lev)
    se = np.sqrt(np.sum((w[:, None] * res) ** 2, axis=0))
    tval = beta[1] / se
    pval = 2.0 * student_t.sf(np.abs(tval), df=n - p)
    res_sd = np.sqrt(np.sum(res ** 2, axis=0) / (n - p))
    d_adj = beta[1] / res_sd
    return pval, benjamini_hochberg(pval), d_adj


def freedman_lane_ancova(
    y: np.ndarray, group: np.ndarray, cov: np.ndarray, n_perm: int = 2000, seed: int = 0
) -> dict[str, float]:
    """Freedman-Lane permutation ANCOVA for binary group adjusting for covariates."""
    ok = np.isfinite(y) & np.all(np.isfinite(cov), axis=1)
    y = y[ok].astype(np.float64)
    g = group[ok].astype(np.float64)
    z = cov[ok].astype(np.float64)
    z_i = np.column_stack([np.ones(len(z)), z])
    x_full = np.column_stack([z_i, g])

    beta_r, _, _, _ = np.linalg.lstsq(z_i, y, rcond=None)
    y_hat_r = z_i @ beta_r
    e_r = y - y_hat_r

    q_full, _ = np.linalg.qr(x_full)
    dof = len(y) - x_full.shape[1]
    res_obs = y - q_full @ (q_full.T @ y)
    t_obs = float(abs(q_full[:, -1] @ y) / np.sqrt(np.sum(res_obs ** 2) / dof))

    beta_f, _, _, _ = np.linalg.lstsq(x_full, y, rcond=None)
    adj_diff = float(beta_f[-1])
    adj_d = cohens_d(e_r[g == 1], e_r[g == 0])

    rng = np.random.default_rng(seed)
    ge = 0
    for _ in range(n_perm):
        y_star = y_hat_r + e_r[rng.permutation(len(y))]
        res_star = y_star - q_full @ (q_full.T @ y_star)
        t_star = float(abs(q_full[:, -1] @ y_star) / np.sqrt(np.sum(res_star ** 2) / dof))
        if t_star >= t_obs - 1e-12:
            ge += 1
    return {
        "n": int(len(y)),
        "adj_diff": adj_diff,
        "adj_d": adj_d,
        "perm_p": float((ge + 1.0) / (n_perm + 1.0)),
        "raw_d": cohens_d(y[g == 1], y[g == 0]),
    }
