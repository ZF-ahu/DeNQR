"""Step 1: Train Deconfounded Normative Quantile Regression (DeNQR) models (Section III-A).

Jointly estimates additive site offsets and demographic effects across the four healthy cohorts
(CHBMP, Dortmund, MCEF, TDBRAIN) and trains conditional diagonal PICNN models in both the 128D
neurophysiological and 24D frozen CBraMod latent spaces.

Usage:
    python scripts/01_train_normative.py --config configs/default_paths.yaml
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from denqr.config import load_config, resolve_path
from denqr.normative import DeNQRModel


def main() -> None:
    parser = argparse.ArgumentParser(description="Train 128D and 24D DeNQR normative models.")
    parser.add_argument("--config", type=str, default=None, help="Path to YAML config file.")
    parser.add_argument("--epochs", type=int, default=None, help="Override training epochs.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    h_cfg = cfg["normative_training"]
    out_dir = resolve_path(cfg["paths"]["normative_models_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    meta_path = resolve_path(cfg["paths"]["healthy_metadata_tsv"])
    feat128_path = resolve_path(cfg["paths"]["healthy_features128_npz"])
    feat24_path = resolve_path(cfg["paths"]["healthy_features24_npz"])

    meta = pd.read_csv(meta_path, sep="\t")
    y128 = np.load(feat128_path, allow_pickle=False)["y"]
    y24 = np.load(feat24_path, allow_pickle=False)["y"]

    fit_mask = meta["role"].eq("fit").to_numpy()
    cal_mask = meta["role"].eq("calibration").to_numpy()

    epochs = args.epochs or int(h_cfg.get("epochs", 35))
    for name, y_mat in [("denqr_128d", y128), ("denqr_24d", y24)]:
        print(f"Training {name} on N_fit={fit_mask.sum()}, N_cal={cal_mask.sum()} (D={y_mat.shape[1]})...")
        model = DeNQRModel(
            width=int(h_cfg.get("width", 48)),
            epochs=epochs,
            batch_size=int(h_cfg.get("batch_size", 48)),
            inner_steps=int(h_cfg.get("inner_steps", 35)),
            lr=float(h_cfg.get("lr", 1e-3)),
            weight_decay=float(h_cfg.get("weight_decay", 1e-4)),
            seed=int(h_cfg.get("seed", 20261105)),
        ).fit(meta.loc[fit_mask], y_mat[fit_mask], meta.loc[cal_mask], y_mat[cal_mask], deconfound_sites=True)

        model.save(out_dir / name)
        z_cal = model.score_z(meta.loc[cal_mask], y_mat[cal_mask], draws=int(h_cfg.get("draws", 4096)))
        cov95 = 100.0 * float(np.mean(np.abs(z_cal) <= 1.96))
        print(f"  Saved {name} -> {out_dir / name} | Calibration 95% coverage = {cov95:.1f}%")


if __name__ == "__main__":
    main()
