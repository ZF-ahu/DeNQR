"""Step 2: Run 10-seed x 5-fold 3-Branch DeNQR Classification, Ablations & Permutation Tests (Sections III-C--III-D; Tables II--III).

Evaluates:
  - Full 3-branch equal-weight DeNQR ensemble: (P_A + P_B + P_C) / 3
  - Branch ablations (w/o MIL, w/o LDA, w/o LR, single branches A, B, C)
  - Subject-level paired two-sided sign-flip permutation tests (50,000 permutations) + BH-FDR.

Usage:
    python scripts/02_run_benchmarks_and_ablations.py --config configs/default_paths.yaml
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from denqr.classifier import (
    BranchALR,
    BranchBLDA,
    compute_classification_metrics,
    fuse_three_branches,
    train_window_mil,
)
from denqr.config import load_config, resolve_path
from denqr.stats import benjamini_hochberg, sign_flip_permutation_p


def main() -> None:
    parser = argparse.ArgumentParser(description="Run DeNQR 10x5 CV benchmarks and ablations.")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--device", type=str, default="cpu")
    args = parser.parse_args()

    cfg = load_config(args.config)
    in_npz = resolve_path(cfg["paths"]["iowa_denqr_inputs_npz"])
    part_json = resolve_path(cfg["paths"]["iowa_fold_partitions_json"])
    out_dir = resolve_path(cfg["paths"]["ablation_output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    data = np.load(in_npz, allow_pickle=False)
    ids = pd.Index(data["ids"].astype(str))
    labels = data["labels"].astype(int)
    demo = data["demo"].astype(np.float64)
    x128 = data["x128"].astype(np.float64)          # (N, 3, 130): [demo(2), z128(128)]
    draws128 = data["draws128"].astype(np.float64) if "draws128" in data.files else None
    z24_parts = data["z24_parts"].astype(np.float64)  # (N, 3, 24)
    z24_win = data["z24_win"].astype(np.float32)    # (N, 50, 24)
    partitions = json.loads(part_json.read_text(encoding="utf-8"))

    x154 = [np.c_[x128[:, s], z24_parts[:, s]] for s in (0, 1, 2)]
    rows = []

    for entry in partitions:
        seed, fold = int(entry["seed"]), int(entry["fold"])
        tr = ids.get_indexer(entry["train"])
        te = ids.get_indexer(entry["test"])
        inner_vals = [np.flatnonzero(np.isin(tr, ids.get_indexer(g))) for g in entry["inner_validation"]]

        # Branch A: 64-bag stability-weighted L2-LR on 128D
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

        # Branch B: 64-bag Shrinkage-LDA on 154D
        br_b = BranchBLDA(n_bags=64, seed=seed * 1000 + fold).fit(x154[0][tr], labels[tr])
        p_b = br_b.predict_proba(x154[0][te], x154[1][te], x154[2][te], w_first=wf)

        # Branch C: Gated-Attention Temporal-MIL on 24D windows (averaged across inner folds)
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
                    "DeNQR_Full": float(p_ens[i_loc]),
                    "wo_C": float(0.5 * (p_a[i_loc] + p_b[i_loc])),
                    "wo_B": float(0.5 * (p_a[i_loc] + p_c[i_loc])),
                    "wo_A": float(0.5 * (p_b[i_loc] + p_c[i_loc])),
                    "only_A": float(p_a[i_loc]),
                    "only_B": float(p_b[i_loc]),
                    "only_C": float(p_c[i_loc]),
                }
            )

    pred_df = pd.DataFrame(rows)
    pred_df.to_csv(out_dir / "denqr_ablation_predictions.csv", index=False)

    models = ["DeNQR_Full", "wo_C", "wo_B", "wo_A", "only_A", "only_B", "only_C"]
    summary_rows, test_rows = [], []
    full_subj_acc = (
        pred_df.assign(hit=((pred_df["DeNQR_Full"] > 0.5).astype(int) == pred_df["label"]).astype(float))
        .groupby("id")["hit"]
        .mean()
    )

    for m in models:
        seed_metrics = [
            compute_classification_metrics(g["label"].to_numpy(), g[m].to_numpy())
            for _, g in pred_df.groupby("seed")
        ]
        df_m = pd.DataFrame(seed_metrics)
        row = {"model": m}
        for col in df_m.columns:
            row[f"{col}_mean"] = float(df_m[col].mean())
            row[f"{col}_sd"] = float(df_m[col].std(ddof=1))
        summary_rows.append(row)

        if m != "DeNQR_Full":
            cand_subj_acc = (
                pred_df.assign(hit=((pred_df[m] > 0.5).astype(int) == pred_df["label"]).astype(float))
                .groupby("id")["hit"]
                .mean()
            )
            diff = (full_subj_acc - cand_subj_acc).to_numpy()
            test_rows.append(
                {
                    "comparison": f"DeNQR_Full vs {m}",
                    "delta_acc": float(diff.mean()),
                    "perm_p": sign_flip_permutation_p(diff, n_flips=50000),
                }
            )

    test_df = pd.DataFrame(test_rows)
    test_df["fdr_q"] = benjamini_hochberg(test_df["perm_p"].to_numpy())
    pd.DataFrame(summary_rows).to_csv(out_dir / "denqr_ablation_summary.csv", index=False)
    test_df.to_csv(out_dir / "denqr_ablation_tests.csv", index=False)
    print(f"Saved ablation summary and permutation tests to {out_dir}")


if __name__ == "__main__":
    main()
