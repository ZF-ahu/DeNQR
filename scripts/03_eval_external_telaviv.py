"""Step 3: Strictly Zero-Shot External Clinical Cohort Evaluation (Iowa -> Tel Aviv, Section III.E).

Trains DeNQR 3-branch ensemble exclusively on Iowa (N=138) and evaluates without any
target-site refitting or calibration on Tel Aviv (N=128 full & age/sex-matched subset).

Usage:
    python scripts/03_eval_external_telaviv.py --config configs/default_paths.yaml
"""
from __future__ import annotations

import argparse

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


def main() -> None:
    parser = argparse.ArgumentParser(description="Zero-shot external evaluation on Tel Aviv cohort.")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--device", type=str, default="cpu")
    args = parser.parse_args()

    cfg = load_config(args.config)
    iw = np.load(resolve_path(cfg["paths"]["iowa_denqr_inputs_npz"]), allow_pickle=False)
    tv = np.load(resolve_path(cfg["paths"]["telaviv_denqr_inputs_npz"]), allow_pickle=False)
    out_dir = resolve_path(cfg["paths"]["external_output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    y_iw = iw["labels"].astype(int)
    demo_iw = iw["demo"].astype(np.float64)
    x128_iw = iw["x128"].astype(np.float64)
    z24_iw = iw["z24_parts"].astype(np.float64)
    win_iw = iw["z24_win"].astype(np.float32)

    ids_tv = tv["ids"].astype(str)
    y_tv = tv["labels"].astype(int)
    demo_tv = tv["demo"].astype(np.float64)
    x128_tv = tv["x128"].astype(np.float64)
    z24_tv = tv["z24_parts"].astype(np.float64)
    win_tv = tv["z24_win"].astype(np.float32)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=20261123)
    inner_vals = [va for _, va in skf.split(x128_iw[:, 0], y_iw)]

    br_a = BranchALR(n_bags=64, seed=20261123).fit(x128_iw[:, 0], y_iw, inner_vals)
    p_a, wf = br_a.predict_proba(x128_tv[:, 0], x128_tv[:, 1], x128_tv[:, 2])

    x154_iw = np.c_[x128_iw[:, 0], z24_iw[:, 0]]
    x154_tv = [np.c_[x128_tv[:, s], z24_tv[:, s]] for s in (0, 1, 2)]
    br_b = BranchBLDA(n_bags=64, seed=20261123).fit(x154_iw, y_iw)
    p_b = br_b.predict_proba(x154_tv[0], x154_tv[1], x154_tv[2], w_first=wf)

    c_preds = [
        train_window_mil(
            win_iw[tr], demo_iw[tr], y_iw[tr],
            win_iw[va], demo_iw[va], y_iw[va],
            win_tv, demo_tv,
            seed=20261123 + k, device=args.device,
        )
        for k, (tr, va) in enumerate(skf.split(win_iw, y_iw))
    ]
    p_c = np.mean(c_preds, axis=0)
    p_ens = fuse_three_branches(p_a, p_b, p_c)

    out_df = pd.DataFrame(
        {
            "id": ids_tv,
            "label": y_tv,
            "DeNQR_A": p_a,
            "DeNQR_B": p_b,
            "DeNQR_C": p_c,
            "DeNQR_Equal": p_ens,
        }
    )
    out_df.to_csv(out_dir / "telaviv_zeroshot_predictions.csv", index=False)

    metrics = compute_classification_metrics(y_tv, p_ens)
    print("Tel Aviv Zero-Shot DeNQR Performance:")
    for k, v in metrics.items():
        print(f"  {k:20s}: {v:.4f}")


if __name__ == "__main__":
    main()
