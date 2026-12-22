"""Zero-leakage PD subtyping (10-seed x 5-fold OOF consensus K=2) and locked-centroid transfer."""
from __future__ import annotations

import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler


def fit_apply_residualization(
    X_tr: np.ndarray, cov_tr: np.ndarray, X_te: np.ndarray, cov_te: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """OLS covariate residualization fitted strictly on training subjects."""
    d_tr = np.column_stack([np.ones(len(cov_tr)), cov_tr])
    beta, _, _, _ = np.linalg.lstsq(d_tr, X_tr, rcond=None)
    r_tr = X_tr - d_tr @ beta
    d_te = np.column_stack([np.ones(len(cov_te)), cov_te])
    r_te = X_te - d_te @ beta
    return r_tr, r_te


def run_oof_consensus_subtyping(
    z24_pd: np.ndarray,
    cov_pd: np.ndarray,
    burden_anchor: np.ndarray | None = None,
    n_seeds: int = 10,
    n_folds: int = 5,
    base_seed: int = 20261120,
) -> dict[str, np.ndarray]:
    """Run leak-free OOF K=2 clustering and return consensus S0/S1 labels + locked centroids.

    Polarity is anchored unsupervisedly so that S1 represents the higher deviation-burden subtype
    (higher mean L2 norm of residualized z24, or higher ``burden_anchor`` if provided).
    """
    n = len(z24_pd)
    oof_mat = np.zeros((n_seeds, n), dtype=int)

    for s in range(n_seeds):
        kf = KFold(n_splits=n_folds, shuffle=True, random_state=base_seed + s)
        oof_lbl = np.zeros(n, dtype=int)
        for tr, te in kf.split(z24_pd):
            r_tr, r_te = fit_apply_residualization(z24_pd[tr], cov_pd[tr], z24_pd[te], cov_pd[te])
            scaler = StandardScaler().fit(r_tr)
            x_tr, x_te = scaler.transform(r_tr), scaler.transform(r_te)
            km = KMeans(n_clusters=2, n_init=50, random_state=base_seed + s).fit(x_tr)
            tr_lbl = km.labels_
            anchor = burden_anchor[tr] if burden_anchor is not None else np.linalg.norm(x_tr, axis=1)
            if anchor[tr_lbl == 1].mean() < anchor[tr_lbl == 0].mean():
                te_lbl = 1 - km.predict(x_te)
            else:
                te_lbl = km.predict(x_te)
            oof_lbl[te] = te_lbl
        oof_mat[s] = oof_lbl

    prob_s1 = oof_mat.mean(axis=0)
    consensus = (prob_s1 >= 0.5).astype(int)
    pair_aris = [
        float(adjusted_rand_score(oof_mat[i], oof_mat[j]))
        for i in range(n_seeds)
        for j in range(i + 1, n_seeds)
    ]
    oof_ari = float(np.mean(pair_aris)) if pair_aris else 1.0

    # Compute locked full-discovery centroids in residualized & standardized space
    r_all, _ = fit_apply_residualization(z24_pd, cov_pd, z24_pd, cov_pd)
    scaler_all = StandardScaler().fit(r_all)
    x_all = scaler_all.transform(r_all)
    centroid_s0 = x_all[consensus == 0].mean(axis=0)
    centroid_s1 = x_all[consensus == 1].mean(axis=0)

    return {
        "consensus_labels": consensus,
        "prob_s1": prob_s1,
        "oof_ari": oof_ari,
        "centroid_s0": centroid_s0,
        "centroid_s1": centroid_s1,
        "x_resid_std": x_all,
    }


def assign_locked_centroids(
    z24_ext: np.ndarray,
    cov_ext: np.ndarray,
    centroid_s0: np.ndarray,
    centroid_s1: np.ndarray,
) -> dict[str, np.ndarray]:
    """Protocol B external transfer: unsupervised within-cohort residualization -> locked centroids.

    Returns nearest-centroid assignments (0=S0, 1=S1) and continuous locked S1 margin (d0 - d1).
    """
    r_ext, _ = fit_apply_residualization(z24_ext, cov_ext, z24_ext, cov_ext)
    x_ext = StandardScaler().fit_transform(r_ext)
    d0 = np.linalg.norm(x_ext - centroid_s0[None, :], axis=1)
    d1 = np.linalg.norm(x_ext - centroid_s1[None, :], axis=1)
    margin = d0 - d1  # positive -> closer to S1
    labels = (margin > 0.0).astype(int)
    return {
        "labels": labels,
        "s1_margin": margin,
        "d0": d0,
        "d1": d1,
    }
