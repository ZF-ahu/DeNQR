"""Neurophysiological (68D PSD + 60D wPLI) and Foundation Model (CBraMod 24D) feature extraction."""
from __future__ import annotations

import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import detrend, welch
import torch

REGIONS: dict[str, list[str]] = {
    "frontal": ["Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8"],
    "central": ["C3", "C4"],
    "temporal": ["T7", "T8"],
    "parietal": ["P7", "P3", "P4", "P8"],
    "occipital": ["O1", "O2"],
}
CHANNELS_17: list[str] = sum(REGIONS.values(), [])
CBRAMOD_INPUT_ORDER: tuple[str, ...] = (
    "Fp1", "Fp2", "F3", "F4", "C3", "C4", "P3", "P4", "O1", "O2",
    "F7", "F8", "T7", "T8", "P7", "P8", "Fz",
)
BANDS: dict[str, tuple[float, float]] = {
    "delta": (1.0, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 13.0),
    "beta": (13.0, 30.00001),
}


def psd68_feature_names() -> list[str]:
    """Return canonical 68D spectral power feature names (17 channels x 4 bands)."""
    return [f"log10_uV2_{ch}_{band}" for ch in CHANNELS_17 for band in BANDS]


def wpli60_edges_and_groups():
    """Return all 136 sensor pairs and 15 ROI-pair groupings (x 4 bands = 60 features)."""
    edges = list(itertools.combinations(range(len(CHANNELS_17)), 2))
    edge_lookup = {pair: idx for idx, pair in enumerate(edges)}
    region_names = list(REGIONS.keys())
    groups = []
    for a, reg_a in enumerate(region_names):
        for b, reg_b in enumerate(region_names):
            if b < a:
                continue
            indices = []
            for i, j in edges:
                ci, cj = CHANNELS_17[i], CHANNELS_17[j]
                if a == b:
                    ok = ci in REGIONS[reg_a] and cj in REGIONS[reg_a]
                else:
                    ok = (ci in REGIONS[reg_a] and cj in REGIONS[reg_b]) or (
                        cj in REGIONS[reg_a] and ci in REGIONS[reg_b]
                    )
                if ok:
                    indices.append(edge_lookup[(i, j)])
            groups.append((reg_a, reg_b, indices))

    rows = []
    for band, (lo, hi) in BANDS.items():
        for reg_a, reg_b, indices in groups:
            rows.append(
                {
                    "feature": f"dbsq_wpli__{band}__{reg_a}__{reg_b}",
                    "band": band,
                    "region_a": reg_a,
                    "region_b": reg_b,
                    "edge_count": len(indices),
                    "fmin": lo,
                    "fmax": min(hi, 30.0),
                }
            )
    return np.asarray(edges, dtype=int), groups, pd.DataFrame(rows)


def extract_psd68(epochs_v: np.ndarray, sfreq: float = 200.0) -> tuple[np.ndarray, list[str]]:
    """Extract 68D log10(uV^2) band power via Welch's method and median across epochs.

    Parameters
    ----------
    epochs_v : ndarray, shape (n_epochs, 17, n_samples)
        Preprocessed EEG epochs in Volts ordered according to ``CHANNELS_17``.
    sfreq : float
        Sampling frequency in Hz (default 200 Hz, 2 s = 400 samples).
    """
    if epochs_v.ndim != 3 or epochs_v.shape[1] != len(CHANNELS_17):
        raise ValueError(f"Expected (n_epochs, {len(CHANNELS_17)}, n_samples), got {epochs_v.shape}")
    n_samples = epochs_v.shape[-1]
    freq, psd = welch(
        epochs_v * 1e6,
        fs=sfreq,
        nperseg=n_samples,
        noverlap=n_samples // 2,
        window="hann",
        detrend="constant",
        axis=-1,
    )
    df = freq[1] - freq[0]
    names = psd68_feature_names()
    epoch_vals = []
    for ch_idx, _ in enumerate(CHANNELS_17):
        for lo, hi in BANDS.values():
            mask = (freq >= lo) & (freq < hi)
            epoch_vals.append(psd[:, ch_idx, mask].sum(axis=-1) * df)
    epoch_mat = np.stack(epoch_vals, axis=1)  # (n_epochs, 68)
    feat68 = np.log10(np.maximum(np.median(epoch_mat, axis=0), 1e-12))
    return feat68.astype(np.float64), names


def extract_wpli60(epochs_v: np.ndarray, sfreq: float = 200.0) -> tuple[np.ndarray, list[str]]:
    """Extract 60D ROI-averaged debiased squared weighted Phase Lag Index (wPLI).

    Negative debiased squared estimates are preserved without clipping or square-rooting.
    """
    if epochs_v.ndim != 3 or epochs_v.shape[1] != len(CHANNELS_17) or len(epochs_v) < 2:
        raise ValueError("Need >= 2 epochs with 17 canonical channels.")
    edges, groups, meta = wpli60_edges_and_groups()
    n_samples = epochs_v.shape[-1]
    freqs = np.fft.rfftfreq(n_samples, d=1.0 / sfreq)
    window = np.hanning(n_samples)
    spec = np.fft.rfft(detrend(epochs_v, axis=-1, type="constant") * window, axis=-1)
    imag = (spec[:, edges[:, 0]] * spec[:, edges[:, 1]].conj()).imag
    total = imag.sum(axis=0)
    absolute = np.abs(imag).sum(axis=0)
    squared = np.square(imag).sum(axis=0)
    denom = absolute ** 2 - squared
    dbsq = np.divide(
        total ** 2 - squared,
        denom,
        out=np.full_like(total, np.nan),
        where=denom > (absolute ** 2) * 1e-12,
    )
    vals = []
    for lo, hi in BANDS.values():
        sel = (freqs >= lo) & (freqs < hi)
        band_edge = dbsq[:, sel].mean(axis=1)
        for _, _, indices in groups:
            vals.append(float(band_edge[indices].mean()))
    return np.asarray(vals, dtype=np.float64), meta["feature"].tolist()


def extract_neurophys128(epochs_v: np.ndarray, sfreq: float = 200.0) -> tuple[np.ndarray, list[str]]:
    """Extract the complete 128D neurophysiological feature vector (68D PSD + 60D wPLI)."""
    p68, p_names = extract_psd68(epochs_v, sfreq=sfreq)
    w60, w_names = extract_wpli60(epochs_v, sfreq=sfreq)
    return np.concatenate([p68, w60], axis=0), p_names + w_names


@torch.inference_mode()
def extract_cbramod_regional_embeddings(
    epochs_v: np.ndarray,
    cbramod_repo_dir: str | Path,
    weights_path: str | Path,
    device: str | torch.device = "cpu",
    batch_size: int = 50,
    input_scale: float = 10000.0,
) -> np.ndarray:
    """Extract 1000D (5 regions x 200D) frozen CBraMod window embeddings.

    Parameters
    ----------
    epochs_v : ndarray, shape (n_windows, 17, 400)
        2-second EEG windows at 200 Hz ordered by ``CHANNELS_17`` (in Volts).
    cbramod_repo_dir : path
        Local clone of the official CBraMod repository containing ``models/cbramod.py``.
    weights_path : path
        Path to pretrained CBraMod weights (``pretrained_weights.pth``).
    """
    repo_dir = Path(cbramod_repo_dir)
    if str(repo_dir) not in sys.path:
        sys.path.insert(0, str(repo_dir))
    from models import cbramod  # type: ignore

    dev = torch.device(device)
    model = cbramod.CBraMod().float()
    state = torch.load(weights_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    model = model.to(dev).eval().requires_grad_(False)

    perm = [CHANNELS_17.index(ch) for ch in CBRAMOD_INPUT_ORDER]
    groups = [[CBRAMOD_INPUT_ORDER.index(ch) for ch in chs] for chs in REGIONS.values()]
    n_win = len(epochs_v)
    normalized = np.ascontiguousarray(epochs_v[:, perm] * input_scale, dtype=np.float32)
    patches = normalized.reshape(n_win, len(perm), 2, 200)

    out = []
    for start in range(0, n_win, batch_size):
        tensor = torch.from_numpy(patches[start : start + batch_size]).to(dev)
        feats = model.encoder(model.patch_embedding(tensor, None))
        pooled = torch.cat([feats[:, grp].mean(dim=(1, 2)) for grp in groups], dim=1)
        out.append(pooled.cpu().numpy())
    return np.concatenate(out, axis=0).astype(np.float64)


def project_pca24(
    embeddings_1000d: np.ndarray,
    pca_mean: np.ndarray,
    pca_components: np.ndarray,
    scaler_mean: np.ndarray | None = None,
    scaler_scale: np.ndarray | None = None,
) -> np.ndarray:
    """Standardize (when scaler statistics are provided) and project 1000D CBraMod embeddings to 24D PCA."""
    x = np.asarray(embeddings_1000d, dtype=np.float64)
    if scaler_mean is not None and scaler_scale is not None:
        x = (x - scaler_mean) / np.maximum(scaler_scale, 1e-8)
    return (x - pca_mean) @ pca_components.T
