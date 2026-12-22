"""Self-contained synthetic demo verifying the full DeNQR pipeline in ~10 seconds.

Demonstrates without requiring any external clinical EEG downloads:
  1. 128D neurophysiological feature extraction (68D PSD + 60D debiased squared wPLI)
     from synthetic 17-channel, 200 Hz, 2-second EEG epochs.
  2. Multi-site healthy normative training with OLS site-offset deconfounding
     (4 sites: CHBMP, Dortmund, MCEF, TDBRAIN) + FrozenQuantileMap autograd parity verification.
  3. Normative z-score inference on a simulated PD vs HC clinical cohort with two
     heterogeneous subtypes (S0 mild, S1 severe).
  4. Multiscale 3-branch classification (Branch A LR + Branch B LDA + Branch C WindowMIL)
     and equal-weight ensemble evaluation + subject-level sign-flip permutation test.
  5. Zero-leakage OOF consensus K=2 PD subtyping and locked-centroid external transfer.

Usage:
    python examples/run_synthetic_demo.py
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from baselines.sa_cfm import OTCFMLoss, build_sa_cfm_24d, build_sa_cfm_128d, reverse_integrate_ode
from baselines.eeg_models import Medformer
from denqr.classifier import (
    BranchALR,
    BranchBLDA,
    compute_classification_metrics,
    fuse_three_branches,
    train_window_mil,
)
from denqr.features import CHANNELS_17, extract_neurophys128
from denqr.normative import DeNQRModel, FrozenQuantileMap, conformal_threshold
from denqr.stats import benjamini_hochberg, freedman_lane_ancova, hedges_g, sign_flip_permutation_p
from denqr.subtyping import assign_locked_centroids, run_oof_consensus_subtyping
import torch


def main() -> None:
    t0 = time.time()
    rng = np.random.default_rng(2026)

    print("[1/5] Verifying 128D neurophysiological feature extraction (68D PSD + 60D wPLI)...")
    synth_epochs = rng.normal(0.0, 15e-6, size=(12, len(CHANNELS_17), 400))
    feat128, names128 = extract_neurophys128(synth_epochs, sfreq=200.0)
    assert feat128.shape == (128,) and len(names128) == 128 and np.isfinite(feat128).all()
    print(f"      Extracted {len(names128)} finite features (68 PSD + 60 wPLI).")

    print("[2/5] Training DeNQR normative model with 4-site biological-preserving deconfounding...")
    n_fit, n_cal, d_demo = 120, 40, 12
    sites = np.array(["CHBMP", "Dortmund", "MCEF", "TDBRAIN"])
    true_site_bias = {s: rng.normal(0.0, 0.9, size=d_demo) for s in sites}

    def sample_healthy(n: int):
        age = rng.uniform(25.0, 80.0, size=n)
        sex = rng.choice(["F", "M"], size=n)
        site = rng.choice(sites, size=n)
        bio = 0.02 * (age - 55.0)[:, None] + 0.25 * (sex == "M")[:, None]
        y = bio + rng.normal(0.0, 1.0, size=(n, d_demo))
        for s in sites:
            y[site == s] += true_site_bias[s]
        meta = pd.DataFrame({"age": age, "sex": sex, "site": site})
        return meta, y

    meta_fit, y_fit = sample_healthy(n_fit)
    meta_cal, y_cal = sample_healthy(n_cal)
    denqr = DeNQRModel(width=24, epochs=5, batch_size=32, inner_steps=15, seed=42).fit(
        meta_fit, y_fit, meta_cal, y_cal, deconfound_sites=True
    )
    z_cal = denqr.score_z(meta_cal, y_cal, draws=256)
    cov95 = float(np.mean(np.abs(z_cal) <= 1.96))
    r95 = conformal_threshold(denqr.calibration_radii, alpha=0.05)

    # Verify algebraic FrozenQuantileMap matches PyTorch autograd
    cond_check = denqr._encode_age_sex(meta_cal.iloc[:3], denqr.transform["age_mean"], denqr.transform["age_scale"])
    max_err = FrozenQuantileMap(denqr.model, denqr.transform["reverse"], cond_check).validate()
    print(f"      Calibrated 95% coverage={cov95:.3f} | Conformal R95={r95:.2f} | FrozenMap err={max_err:.2e}")

    print("[3/5] Running 3-branch multiscale classifier (Branch A LR + Branch B LDA + Branch C MIL)...")
    n_hc, n_s0, n_s1 = 40, 35, 35
    n_tot = n_hc + n_s0 + n_s1
    y_lbl = np.array([0] * n_hc + [1] * (n_s0 + n_s1))
    demo = np.column_stack([rng.normal(66.0, 7.0, n_tot), rng.integers(0, 2, n_tot)])

    # Simulate normative deviation features (128D + 24D + 50x24D windows)
    z128 = rng.normal(0.0, 1.0, size=(n_tot, 128))
    z128[n_hc:, :12] += 0.75
    z128[n_hc + n_s0 :, :12] += 0.65

    z24 = rng.normal(0.0, 1.0, size=(n_tot, 24))
    z24[n_hc:, :6] += 0.65
    z24[n_hc + n_s0 :, :6] += 1.05
    z24_win = z24[:, None, :] + rng.normal(0.0, 0.55, size=(n_tot, 20, 24))

    tr = np.r_[np.arange(0, 28), np.arange(n_hc, n_hc + 25), np.arange(n_hc + n_s0, n_hc + n_s0 + 25)]
    va = np.r_[np.arange(28, 34), np.arange(n_hc + 25, n_hc + 30), np.arange(n_hc + n_s0 + 25, n_hc + n_s0 + 30)]
    te = np.setdiff1d(np.arange(n_tot), np.r_[tr, va])

    x130 = np.c_[demo, z128]
    x154 = np.c_[demo, z128, z24]
    p_a, wf = BranchALR(n_bags=16, seed=1).fit(x130[tr], y_lbl[tr]).predict_proba(x130[te])
    p_b = BranchBLDA(n_bags=16, seed=1).fit(x154[tr], y_lbl[tr]).predict_proba(x154[te], w_first=wf)
    p_c = train_window_mil(
        z24_win[tr], demo[tr], y_lbl[tr],
        z24_win[va], demo[va], y_lbl[va],
        z24_win[te], demo[te],
        seed=1, max_epochs=15,
    )
    p_ens = fuse_three_branches(p_a, p_b, p_c)
    metrics = compute_classification_metrics(y_lbl[te], p_ens)
    diff_hit = ((p_ens > 0.5).astype(int) == y_lbl[te]).astype(float) - ((p_c > 0.5).astype(int) == y_lbl[te]).astype(float)
    p_perm = sign_flip_permutation_p(diff_hit, n_flips=2000)
    _ = benjamini_hochberg(np.array([p_perm, 0.04]))
    print(f"      Ensemble Acc={metrics['accuracy']:.3f}, AUROC={metrics['auc']:.3f}, perm P={p_perm:.4f}")

    print("[4/5] Running zero-leakage OOF PD subtyping & locked-centroid external transfer...")
    pd_z24 = z24[n_hc:]
    pd_cov = demo[n_hc:]
    sub = run_oof_consensus_subtyping(pd_z24, pd_cov, n_seeds=3, n_folds=5)
    synth_moca = 26.0 - 3.2 * (np.arange(n_s0 + n_s1) >= n_s0) + rng.normal(0.0, 2.2, size=n_s0 + n_s1)
    anc = freedman_lane_ancova(synth_moca, sub["consensus_labels"], pd_cov, n_perm=500)

    # Simulated external cohort assigned via locked discovery centroids
    ext_z24 = np.vstack([rng.normal(0.0, 1.0, (30, 24)), rng.normal(0.0, 1.0, (30, 24))])
    ext_z24[30:, :6] += 1.4
    ext_cov = np.column_stack([rng.normal(67.0, 6.0, 60), rng.integers(0, 2, 60)])
    ext = assign_locked_centroids(ext_z24, ext_cov, sub["centroid_s0"], sub["centroid_s1"])
    ext_ctt = 100.0 + 30.0 * (np.arange(60) >= 30) + rng.normal(0.0, 25.0, 60)
    g_ext = hedges_g(ext_ctt[ext["labels"] == 0], ext_ctt[ext["labels"] == 1])
    print(
        f"      Discovery ARI={sub['oof_ari']:.3f}, MoCA adj d={anc['adj_d']:.2f} "
        f"(P={anc['perm_p']:.4f}) | External Hedges' g={g_ext:+.2f}"
    )

    print("[5/5] Smoke-checking baseline architectures (Medformer & 128D/24D SA-CFM)...")
    torch.set_default_dtype(torch.float32)
    med_out = Medformer(n_chans=17, n_times=400)(torch.randn(4, 17, 400))
    assert med_out.shape == (4, 1)
    cfm128 = build_sa_cfm_128d(embed_dim=32, num_heads=4, num_layers=2, cond_dim=2)
    loss_128 = OTCFMLoss()(cfm128, torch.randn(4, 128), torch.randn(4, 2))
    z_128 = reverse_integrate_ode(lambda x, t, c: cfm128(x, t, c), torch.randn(4, 128), torch.randn(4, 2), num_steps=5)
    cfm24 = build_sa_cfm_24d(embed_dim=32, num_heads=4, num_layers=2, cond_dim=2)
    z_24 = reverse_integrate_ode(lambda x, t, c: cfm24(x, t, c), torch.randn(4, 24), torch.randn(4, 2), num_steps=5)
    assert np.isfinite(loss_128.item()) and z_128.shape == (4, 128) and z_24.shape == (4, 24)
    print(f"      Baseline smoke checks passed (SA-CFM 128D loss={loss_128.item():.3f}).")
    print(f"\nALL CHECKS PASSED in {time.time() - t0:.1f} s.")


if __name__ == "__main__":
    main()
