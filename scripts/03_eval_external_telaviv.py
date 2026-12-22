"""Step 3: Independent External Clinical Cohort Evaluation in Tel Aviv (10-Seed x 5-Fold CV, Section III-F).

Evaluates the 3-branch DeNQR ensemble paired with a cohort-trained classifier on the independent,
class-imbalanced Tel Aviv cohort (ds007526, N = 128: 100 PD, 28 HC) using frozen normative
deviation mappings from Step 1, evaluated primarily by AUROC.

Usage:
    python scripts/03_eval_external_telaviv.py --config configs/default_paths.yaml
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from denqr.classifier import (
    BranchALR,
    BranchBLDA,
    compute_classification_metrics,
    fuse_three_branches,
    train_window_mil,
)
from denqr.config import load_config, resolve_path


def _build_default_partitions(ids: pd.Index, labels: np.ndarray, n_seeds: int = 10, n_folds: int = 5):
    entries = []
    for s_idx in range(n_seeds):
        seed = 20261113 + s_idx
        skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
        for fold_idx, (tr, te) in enumerate(skf.split(np.zeros(len(labels)), labels), start=1):
            inner_skf = StratifiedKFold(n_splits=4, shuffle=True, random_state=seed * 10 + fold_idx)
            inner_vals = [ids[tr[va]].tolist() for _, va in inner_skf.split(np.zeros(len(tr)), labels[tr])]
            entries.append(
                {
                    "seed": seed,
                    "fold": fold_idx,
                    "train": ids[tr].tolist(),
                    "test": ids[te].tolist(),
                    "inner_validation": inner_vals,
                }
            )
    return entries


def main() -> None:
    parser = argparse.ArgumentParser(description="Within-cohort 10x5 CV evaluation on Tel Aviv.")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--device", type=str, default="cpu")
    args = parser.parse_args()

    cfg = load_config(args.config)
    tv = np.load(resolve_path(cfg["paths"]["telaviv_denqr_inputs_npz"]), allow_pickle=False)
    out_dir = resolve_path(cfg["paths"]["external_output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    ids = pd.Index(tv["ids"].astype(str))
    labels = tv["labels"].astype(int)
    demo = tv["demo"].astype(np.float64)
    x128 = tv["x128"].astype(np.float64)
    draws128 = tv["draws128"].astype(np.float64) if "draws128" in tv.files else None
    z24_parts = tv["z24_parts"].astype(np.float64)
    z24_win = tv["z24_win"].astype(np.float32)

    part_path = resolve_path(cfg["paths"]["telaviv_fold_partitions_json"])
    if part_path.exists():
        partitions = json.loads(part_path.read_text(encoding="utf-8"))
    else:
        partitions = _build_default_partitions(ids, labels, n_seeds=10, n_folds=5)

    x154 = [np.c_[x128[:, s], z24_parts[:, s]] for s in (0, 1, 2)]
    rows = []

    for entry in partitions:
        seed, fold = int(entry["seed"]), int(entry["fold"])
        tr = ids.get_indexer(entry["train"])
        te = ids.get_indexer(entry["test"])
        inner_vals = [np.flatnonzero(np.isin(tr, ids.get_indexer(g))) for g in entry["inner_validation"]]

        br_a = BranchALR(n_bags=64, seed=seed * 1000 + fold).fit(
            x128[tr, 0],
            labels[tr],
            inner_vals,
            X_first=x128[tr, 1] if draws128 is not None else None,
            X_last=x128[tr, 2] if draws128 is not None else None,
            resampled_z=draws128[tr] if draws128 is not None else None,
        )
        p_a, wf = br_a.predict_proba(
            x128[te, 0],
            x128[te, 1],
            x128[te, 2],
            resampled_z=draws128[te] if draws128 is not None else None,
        )

        br_b = BranchBLDA(n_bags=64, seed=seed * 1000 + fold).fit(x154[0][tr], labels[tr])
        p_b = br_b.predict_proba(x154[0][te], x154[1][te], x154[2][te], w_first=wf)

        c_preds = []
        for k, va_local in enumerate(inner_vals):
            va = tr[va_local]
            fit_local = np.setdiff1d(tr, va)
            c_preds.append(
                train_window_mil(
                    z24_win[fit_local], demo[fit_local], labels[fit_local],
                    z24_win[va], demo[va], labels[va],
                    z24_win[te], demo[te],
                    seed=seed * 100 + fold * 10 + k, device=args.device,
                )
            )
        p_c = np.mean(c_preds, axis=0)
        p_ens = fuse_three_branches(p_a, p_b, p_c)

        for i_loc, subj_idx in enumerate(te):
            rows.append(
                {
                    "seed": seed,
                    "fold": fold,
                    "id": ids[subj_idx],
                    "label": int(labels[subj_idx]),
                    "A_DeNQR": float(p_a[i_loc]),
                    "B_DeNQR": float(p_b[i_loc]),
                    "C_DeNQR": float(p_c[i_loc]),
                    "Equal_DeNQR": float(p_ens[i_loc]),
                }
            )

    oof_df = pd.DataFrame(rows)
    oof_df.to_csv(out_dir / "telaviv_local_cv_oof_predictions.csv", index=False)

    seed_metrics = pd.DataFrame(
        [
            compute_classification_metrics(g["label"].to_numpy(), g["Equal_DeNQR"].to_numpy())
            for _, g in oof_df.groupby("seed")
        ]
    )
    print(f"Tel Aviv Within-Cohort 10x5 CV (N={len(ids)}):")
    for col in seed_metrics.columns:
        print(f"  {col:20s}: {seed_metrics[col].mean():.4f} +/- {seed_metrics[col].std(ddof=1):.4f}")


if __name__ == "__main__":
    main()
