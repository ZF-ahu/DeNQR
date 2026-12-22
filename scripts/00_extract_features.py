"""Step 0: Extract 128D Neurophysiological (68D PSD + 60D wPLI) & Optional 24D CBraMod Features.

Converts preprocessed 17-channel, 200 Hz, 2-second EEG epochs (MNE ``.fif`` files or
``.npz`` arrays shaped ``(n_epochs, 17, 400)`` in Volts) into standardized cohort feature
files consumed by ``01_train_normative.py`` and downstream scripts.

Usage:
    python scripts/00_extract_features.py \
        --manifest data/cohort_manifest.csv \
        --output data/healthy_reference/features128.npz
"""
from __future__ import annotations

import argparse
from pathlib import Path

import mne
import numpy as np
import pandas as pd

from denqr.features import (
    CHANNELS_17,
    extract_cbramod_regional_embeddings,
    extract_neurophys128,
    project_pca24,
)


def load_epochs_array(path: Path, n_windows: int = 50) -> np.ndarray:
    """Load preprocessed (n_windows, 17, 400) EEG array in Volts from .fif or .npz."""
    if path.suffix.lower() == ".npz":
        arr = np.load(path, allow_pickle=False)["epochs"].astype(np.float64)
    else:
        ep = mne.read_epochs(path, preload=True, verbose="ERROR")
        arr = ep.get_data(picks=CHANNELS_17).astype(np.float64)
    if len(arr) < n_windows:
        raise ValueError(f"{path}: expected >= {n_windows} windows, found {len(arr)}")
    # Evenly spaced non-overlapping selection matching fixed-100s protocol
    idx = ((2 * np.arange(n_windows) + 1) * len(arr)) // (2 * n_windows)
    return arr[idx]


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract 128D neurophysiological (+ optional 24D CBraMod) features.")
    parser.add_argument("--manifest", type=str, required=True, help="CSV with columns: id, epochs_path")
    parser.add_argument("--output", type=str, required=True, help="Output .npz path for 128D features.")
    parser.add_argument("--n-windows", type=int, default=50, help="Number of 2s windows per subject (default: 50 = 100s).")
    parser.add_argument("--sfreq", type=float, default=200.0, help="Sampling rate in Hz (default: 200).")
    parser.add_argument("--cbramod-repo", type=str, default=None, help="Optional path to official CBraMod repo.")
    parser.add_argument("--cbramod-weights", type=str, default=None, help="Optional path to CBraMod pretrained_weights.pth.")
    parser.add_argument("--pca-npz", type=str, default=None, help="Optional healthy-fitted PCA transform .npz (mean, components).")
    parser.add_argument("--output-24d", type=str, default=None, help="Optional output .npz path for 24D deep latent features.")
    parser.add_argument("--device", type=str, default="cpu")
    args = parser.parse_args()

    manifest = pd.read_csv(args.manifest)
    ids = manifest["id"].astype(str).to_numpy()
    feats_128, feats_24_mean, feats_24_win = [], [], []
    names_128 = None

    pca_mean = pca_comp = scaler_mean = scaler_scale = None
    if args.pca_npz:
        pca_data = np.load(args.pca_npz, allow_pickle=False)
        pca_mean = pca_data["pca_mean" if "pca_mean" in pca_data.files else "mean"].astype(np.float64)
        pca_comp = pca_data["pca_components" if "pca_components" in pca_data.files else "components"].astype(np.float64)
        if "scaler_mean" in pca_data.files and "scaler_scale" in pca_data.files:
            scaler_mean = pca_data["scaler_mean"].astype(np.float64)
            scaler_scale = pca_data["scaler_scale"].astype(np.float64)

    for i, row in enumerate(manifest.itertuples(index=False), start=1):
        epochs = load_epochs_array(Path(row.epochs_path), n_windows=args.n_windows)
        f128, names_128 = extract_neurophys128(epochs, sfreq=args.sfreq)
        feats_128.append(f128)

        if args.cbramod_repo and args.cbramod_weights:
            emb1000 = extract_cbramod_regional_embeddings(
                epochs, args.cbramod_repo, args.cbramod_weights, device=args.device
            )
            if pca_mean is not None and pca_comp is not None:
                z24_w = project_pca24(
                    emb1000, pca_mean, pca_comp, scaler_mean=scaler_mean, scaler_scale=scaler_scale
                )
                feats_24_win.append(z24_w)
                feats_24_mean.append(z24_w.mean(axis=0))

        if i % 25 == 0 or i == len(manifest):
            print(f"Processed {i}/{len(manifest)} subjects", flush=True)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        ids=ids,
        y=np.stack(feats_128, axis=0),
        feature_names=np.asarray(names_128),
    )
    print(f"Saved 128D features -> {out_path}")

    if feats_24_mean and args.output_24d:
        out24 = Path(args.output_24d)
        out24.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            out24,
            ids=ids,
            y=np.stack(feats_24_mean, axis=0),
            y_windows=np.stack(feats_24_win, axis=0),
        )
        print(f"Saved 24D CBraMod features -> {out24}")


if __name__ == "__main__":
    main()
