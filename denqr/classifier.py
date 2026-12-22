"""Multiscale 3-Branch Deviation Fusion Classifier for PD vs HC Classification.

Branches:
  - Branch A (BranchALR): 64-bag stability-weighted L2-regularized Logistic Regression (128D).
  - Branch B (BranchBLDA): 64-bag Shrinkage-LDA on joint neurophysiological + deep features (154D).
  - Branch C (WindowMIL): Gated-Attention Temporal Multiple-Instance Learning on 24D window trajectories.
  - Ensemble: Fixed equal-weight fusion (P_A + P_B + P_C) / 3.
"""
from __future__ import annotations

import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn

C_GRID = (0.001, 0.01, 0.1, 1.0, 10.0)
STRENGTH_GRID = (0.0, 1.0, 2.0, 4.0, 8.0)


def compute_classification_metrics(y_true: np.ndarray, probs: np.ndarray, threshold: float = 0.5) -> dict[str, float]:
    """Compute Accuracy, Balanced Accuracy, Sensitivity, Specificity, and AUROC."""
    y_true = np.asarray(y_true, dtype=int)
    probs = np.asarray(probs, dtype=np.float64)
    pred = (probs > threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "accuracy": float((tp + tn) / len(y_true)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, pred)),
        "sensitivity": float(tp / max(tp + fn, 1)),
        "specificity": float(tn / max(tn + fp, 1)),
        "auc": float(roc_auc_score(y_true, probs)),
    }


def _make_lr(c_val: float):
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(C=c_val, class_weight="balanced", max_iter=4000),
    )


def _pool_halves(scores_halves: np.ndarray, stab_diff: np.ndarray, strength: float) -> tuple[np.ndarray, np.ndarray]:
    w_first = np.clip(1.0 / (1.0 + np.exp(-strength * stab_diff)), 0.25, 0.75)
    return w_first * scores_halves[:, 0] + (1.0 - w_first) * scores_halves[:, 1], w_first


def _stability_diff_from_draws(clf, X_ref: np.ndarray, resampled_z: np.ndarray) -> np.ndarray:
    """Compute (sigma_2 - sigma_1) / (sigma_1 + sigma_2) from within-half resampled z128 draws."""
    # resampled_z: (n_subj, 2, n_draws, 128); X_ref: (n_subj, 130) with [demo(2), z128(128)]
    demo = np.broadcast_to(X_ref[:, None, None, :2], (*resampled_z.shape[:-1], 2))
    flat = np.concatenate([demo, resampled_z], axis=-1).reshape(-1, X_ref.shape[-1])
    sc = clf.predict_proba(flat)[:, 1].reshape(resampled_z.shape[:-1])
    sd = sc.std(axis=2, ddof=1)
    tot = sd.sum(axis=1)
    return np.divide(sd[:, 1] - sd[:, 0], tot, out=np.zeros_like(tot), where=tot > 0)


class BranchALR:
    """Branch A: 64-bag stability-weighted L2 Logistic Regression on 128D DeNQR deviations."""

    def __init__(self, n_bags: int = 64, c_grid=C_GRID, strength_grid=STRENGTH_GRID, seed: int = 0):
        self.n_bags = n_bags
        self.c_grid = c_grid
        self.strength_grid = strength_grid
        self.seed = seed
        self.best_c: float = 0.1
        self.best_strength: float = 0.0
        self.models: list = []

    def fit(
        self,
        X_full: np.ndarray,
        y: np.ndarray,
        inner_val_splits: list[np.ndarray] | None = None,
        X_first: np.ndarray | None = None,
        X_last: np.ndarray | None = None,
        resampled_z: np.ndarray | None = None,
    ) -> "BranchALR":
        y = np.asarray(y, dtype=int)
        n = len(y)
        if inner_val_splits is not None:
            aucs = {c: [] for c in self.c_grid}
            fold_models: dict[float, list] = {c: [] for c in self.c_grid}
            for val_idx in inner_val_splits:
                tr_mask = np.ones(n, dtype=bool)
                tr_mask[val_idx] = False
                for c in self.c_grid:
                    clf = _make_lr(c).fit(X_full[tr_mask], y[tr_mask])
                    aucs[c].append(roc_auc_score(y[val_idx], clf.decision_function(X_full[val_idx])))
                    fold_models[c].append(clf)
            self.best_c = max(self.c_grid, key=lambda c: float(np.mean(aucs[c])))

            if X_first is not None and X_last is not None and resampled_z is not None:
                halves_val = np.concatenate(
                    [
                        np.column_stack(
                            [m.predict_proba(X_first[vi])[:, 1], m.predict_proba(X_last[vi])[:, 1]]
                        )
                        for m, vi in zip(fold_models[self.best_c], inner_val_splits)
                    ]
                )
                diffs_val = np.concatenate(
                    [
                        _stability_diff_from_draws(m, X_full[vi], resampled_z[vi])
                        for m, vi in zip(fold_models[self.best_c], inner_val_splits)
                    ]
                )
                y_val = y[np.concatenate(inner_val_splits)]
                self.best_strength = max(
                    self.strength_grid,
                    key=lambda s: int(((_pool_halves(halves_val, diffs_val, s)[0] > 0.5) == y_val).sum()),
                )

        rng = np.random.default_rng(self.seed)
        pos = np.flatnonzero(y == 1)
        neg = np.flatnonzero(y == 0)
        self.models = []
        for _ in range(self.n_bags):
            idx = np.concatenate([rng.choice(pos, len(pos), replace=True), rng.choice(neg, len(neg), replace=True)])
            self.models.append(_make_lr(self.best_c).fit(X_full[idx], y[idx]))
        return self

    def predict_proba(
        self,
        X_full: np.ndarray,
        X_first: np.ndarray | None = None,
        X_last: np.ndarray | None = None,
        stab_diff: np.ndarray | None = None,
        resampled_z: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        preds, wfs = [], []
        for clf in self.models:
            if X_first is not None and X_last is not None:
                p1 = clf.predict_proba(X_first)[:, 1]
                p2 = clf.predict_proba(X_last)[:, 1]
                diff = stab_diff
                if diff is None and resampled_z is not None:
                    diff = _stability_diff_from_draws(clf, X_full, resampled_z)
                if diff is not None and self.best_strength > 0:
                    p, wf = _pool_halves(np.column_stack([p1, p2]), diff, self.best_strength)
                else:
                    p = 0.5 * (p1 + p2)
                    wf = np.full(len(X_full), 0.5, dtype=np.float64)
                preds.append(p)
                wfs.append(wf)
            else:
                preds.append(clf.predict_proba(X_full)[:, 1])
                wfs.append(np.full(len(X_full), 0.5, dtype=np.float64))
        return np.mean(preds, axis=0), np.mean(wfs, axis=0)


class BranchBLDA:
    """Branch B: 64-bag Shrinkage-LDA on joint 154D (128D neurophys + 24D deep + 2D demo)."""

    def __init__(self, n_bags: int = 64, seed: int = 0):
        self.n_bags = n_bags
        self.seed = seed
        self.models: list = []

    def fit(self, X_full: np.ndarray, y: np.ndarray) -> "BranchBLDA":
        y = np.asarray(y, dtype=int)
        rng = np.random.default_rng(self.seed)
        pos = np.flatnonzero(y == 1)
        neg = np.flatnonzero(y == 0)
        self.models = []
        for _ in range(self.n_bags):
            idx = np.concatenate([rng.choice(pos, len(pos), replace=True), rng.choice(neg, len(neg), replace=True)])
            clf = make_pipeline(
                StandardScaler(),
                LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"),
            ).fit(X_full[idx], y[idx])
            self.models.append(clf)
        return self

    def predict_proba(
        self,
        X_full: np.ndarray,
        X_first: np.ndarray | None = None,
        X_last: np.ndarray | None = None,
        w_first: np.ndarray | float = 0.5,
    ) -> np.ndarray:
        preds = []
        for clf in self.models:
            if X_first is not None and X_last is not None:
                p1 = clf.predict_proba(X_first)[:, 1]
                p2 = clf.predict_proba(X_last)[:, 1]
                preds.append(w_first * p1 + (1.0 - w_first) * p2)
            else:
                preds.append(clf.predict_proba(X_full)[:, 1])
        return np.mean(preds, axis=0)


class WindowMIL(nn.Module):
    """Branch C: Gated-Attention Temporal Multiple-Instance Learning network on 24D window trajectories."""

    def __init__(
        self,
        in_dim: int = 24,
        hid_dim: int = 64,
        attn_dim: int = 32,
        extra_dim: int = 2,
        dropout: float = 0.35,
    ):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(in_dim, hid_dim),
            nn.LayerNorm(hid_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.attn_v = nn.Linear(hid_dim, attn_dim)
        self.attn_u = nn.Linear(hid_dim, attn_dim)
        self.attn_w = nn.Linear(attn_dim, 1)
        head_in = 2 * hid_dim + extra_dim
        self.head = nn.Sequential(
            nn.LayerNorm(head_in),
            nn.Dropout(dropout),
            nn.Linear(head_in, 1),
        )

    def forward(self, windows: torch.Tensor, extra: torch.Tensor) -> torch.Tensor:
        h = self.proj(windows)
        attn_logits = self.attn_w(torch.tanh(self.attn_v(h)) * torch.sigmoid(self.attn_u(h)))
        alpha = torch.softmax(attn_logits, dim=1)
        attn_pool = (alpha * h).sum(dim=1)
        std_pool = h.std(dim=1, unbiased=False)
        rep = torch.cat([attn_pool, std_pool, extra], dim=1)
        return self.head(rep).squeeze(1)


def train_window_mil(
    X_tr: np.ndarray,
    E_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    E_va: np.ndarray,
    y_va: np.ndarray,
    X_te: np.ndarray,
    E_te: np.ndarray,
    seed: int = 0,
    max_epochs: int = 45,
    device: str | torch.device = "cpu",
) -> np.ndarray:
    """Train Branch C WindowMIL with validation-AUROC checkpoint selection."""
    torch.set_default_dtype(torch.float32)
    torch.manual_seed(seed)
    dev = torch.device(device)

    x_tr_t = torch.from_numpy(np.asarray(X_tr, dtype=np.float32)).to(dev)
    e_tr_t = torch.from_numpy(np.asarray(E_tr, dtype=np.float32)).to(dev)
    y_tr_t = torch.from_numpy(np.asarray(y_tr, dtype=np.float32)).to(dev)
    x_va_t = torch.from_numpy(np.asarray(X_va, dtype=np.float32)).to(dev)
    e_va_t = torch.from_numpy(np.asarray(E_va, dtype=np.float32)).to(dev)
    x_te_t = torch.from_numpy(np.asarray(X_te, dtype=np.float32)).to(dev)
    e_te_t = torch.from_numpy(np.asarray(E_te, dtype=np.float32)).to(dev)

    model = WindowMIL(in_dim=x_tr_t.shape[-1], extra_dim=e_tr_t.shape[1]).to(dev)
    n_pos = float((y_tr == 1).sum())
    n_neg = float((y_tr == 0).sum())
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([n_neg / max(n_pos, 1.0)], device=dev))
    opt = torch.optim.AdamW(model.parameters(), lr=1.2e-3, weight_decay=4e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_epochs)

    n_sub_win = min(40, x_tr_t.shape[1])
    best_auc, best_te = -1.0, None
    for ep in range(max_epochs):
        model.train()
        perm = torch.randperm(len(x_tr_t), device=dev)
        for start in range(0, len(x_tr_t), 24):
            idx = perm[start : start + 24]
            w_idx = torch.randperm(x_tr_t.shape[1], device=dev)[:n_sub_win]
            opt.zero_grad(set_to_none=True)
            loss = criterion(model(x_tr_t[idx][:, w_idx], e_tr_t[idx]), y_tr_t[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()
        if ep >= 6 or ep == max_epochs - 1:
            model.eval()
            with torch.no_grad():
                va_prob = torch.sigmoid(model(x_va_t, e_va_t)).cpu().numpy()
                va_auc = float(roc_auc_score(y_va, va_prob)) if len(np.unique(y_va)) == 2 else 0.5
                if va_auc >= best_auc:
                    best_auc = va_auc
                    best_te = torch.sigmoid(model(x_te_t, e_te_t)).cpu().numpy()
    assert best_te is not None
    return best_te.astype(np.float64)


def fuse_three_branches(p_a: np.ndarray, p_b: np.ndarray, p_c: np.ndarray) -> np.ndarray:
    """Fixed equal-weight 3-branch ensemble: (P_A + P_B + P_C) / 3."""
    return (np.asarray(p_a, dtype=np.float64) + np.asarray(p_b, dtype=np.float64) + np.asarray(p_c, dtype=np.float64)) / 3.0
