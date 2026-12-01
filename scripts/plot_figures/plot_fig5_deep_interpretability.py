"""Generate IEEE TNSRE-compliant Publication Figure 5 v2 (Deep Representation Interpretability):
  fig5_deep_normative_interpretability_v2.{png,pdf}

DOES NOT overwrite the original fig5_deep_normative_interpretability.{png,pdf}.
Strictly follows IEEE TNSRE minimal-text, print-width (18.2 cm, >= 7.5-8 pt) guidelines:
  - Model name unified as DeNQR throughout (zero SiteDeconf leftovers).
  - Parenthesized panel labels (a), (b), (c); short 2-3 word titles; zero stat boxes or code names.
  - Panel (a): Paired diverging forest/lollipop plot of the 8 FDR-significant 24D latent PCs
               (Raw vs DeNQR, HC3 age+sex adjusted d with 95% CI; gold diamonds mark the 2
               DeNQR-only newly unlocked FDR PCs: PC6 and PC7).
  - Panel (b): Balloon (circle-size-encoded) Latent-Physiology-MoCA correlation matrix
               (clean horizontal band labels under Power / wPLI / MoCA; values printed ONLY
               inside P < 0.01 significant circles for maximum readability).
  - Panel (c): Option C1 dual full-cohort (HC vs PD) half-violin Raincloud plots matching Fig. 4d:
               left = Dynamic 2s deviation norm ||z_t||_2; right = 50-fold OOF MIL attention coupling.
"""
import json
from pathlib import Path

from denqr.config import load_config, resolve_path

_CFG = load_config()

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Circle
import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde, mannwhitneyu, pearsonr, t as student_t, wilcoxon

SD_SCRATCH = resolve_path(_CFG['paths']['denqr_artifacts_dir'])
SD_ARCHIVE = resolve_path(_CFG['paths']['results_dir'])
PARTICIPANTS = resolve_path(_CFG['paths']['iowa_participants_tsv'])

OUT_DIR = SD_ARCHIVE / 'sci_figures'
OUT_DIR.mkdir(parents=True, exist_ok=True)

BANDS = ['delta', 'theta', 'alpha', 'beta']

# Print-scaled typography: at 18.2 cm (7.16 in) from 11.4 in canvas (scale = 0.628),
# 12 pt -> 7.5 pt, 13 pt -> 8.2 pt, 14 pt -> 8.8 pt.
plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial', 'DejaVu Sans'],
    'font.size': 11.5,
    'axes.edgecolor': '#2C3E50',
    'axes.linewidth': 0.95,
    'xtick.major.width': 0.9,
    'ytick.major.width': 0.9,
    'xtick.color': '#222222',
    'ytick.color': '#222222',
    'text.color': '#1C2833',
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
})

# Unified Morandi SCI palette matching Fig. 4
C_HC = '#2B5B84'      # Steel navy (HC / negative effect)
C_PD = '#B85D5A'      # Muted terracotta (PD / positive effect)
C_GOLD = '#C6923A'    # Warm ochre gold (DeNQR-only newly unlocked FDR PCs)
C_GOLD_EDGE = '#7A5418'
C_RAW = '#7F8C9A'     # Neutral slate gray (Raw baseline)
C_DARK = '#1C2833'


def hc3_effect_ci(X: np.ndarray, Y: np.ndarray):
    """OLS with HC3 robust SEs -> adjusted Cohen's d, 95% CI half-width, p, BH-FDR q."""
    n, p = X.shape
    inv = np.linalg.inv(X.T @ X)
    proj = inv @ X.T
    beta = proj @ Y
    res = Y - X @ beta
    lev = np.sum(X * (X @ inv), axis=1)
    w = proj[1] / (1.0 - lev)
    se_beta = np.sqrt(np.sum((w[:, None] * res) ** 2, axis=0))
    tval = beta[1] / se_beta
    pval = 2.0 * student_t.sf(np.abs(tval), df=n - p)
    res_sd = np.sqrt(np.sum(res ** 2, axis=0) / (n - p))
    d_adj = beta[1] / res_sd
    se_d = se_beta / res_sd
    t_crit = float(student_t.ppf(0.975, df=n - p))
    ci_half = t_crit * se_d
    order = np.argsort(pval)
    q = np.empty_like(pval)
    q[order] = np.clip(
        np.minimum.accumulate((pval[order] * len(pval) / np.arange(1, len(pval) + 1))[::-1])[::-1],
        0.0, 1.0,
    )
    return d_adj, ci_half, pval, q


def draw_raincloud(ax, groups, colors, labels, rng, half_width=0.34):
    """Clean half-violin (left) + slim boxplot (center) + jittered dots (right), matching Fig. 4d."""
    for idx, (vals, col) in enumerate(zip(groups, colors)):
        vals = np.asarray(vals, dtype=np.float64)
        # Left half-violin KDE
        kde = gaussian_kde(vals, bw_method='scott')
        lo, hi = np.percentile(vals, [1, 99])
        span = max(hi - lo, 1e-6)
        grid = np.linspace(vals.min() - 0.12 * span, vals.max() + 0.12 * span, 200)
        dens = kde(grid)
        dens = dens / dens.max() * half_width
        ax.fill_betweenx(grid, idx - 0.05 - dens, idx - 0.05, facecolor=col, alpha=0.30, edgecolor=col, lw=1.0, zorder=2)

        # Center slim boxplot
        q1, med, q3 = np.percentile(vals, [25, 50, 75])
        iqr = q3 - q1
        w_lo = vals[vals >= q1 - 1.5 * iqr].min()
        w_hi = vals[vals <= q3 + 1.5 * iqr].max()
        bx_x = idx + 0.04
        bx_w = 0.12
        ax.plot([bx_x, bx_x], [w_lo, w_hi], color=C_DARK, lw=1.05, zorder=3)
        ax.add_patch(plt.Rectangle(
            (bx_x - bx_w / 2, q1), bx_w, q3 - q1,
            facecolor=col, edgecolor=C_DARK, lw=0.95, alpha=0.85, zorder=4,
        ))
        ax.plot([bx_x - bx_w / 2, bx_x + bx_w / 2], [med, med], color='white', lw=1.8, zorder=5)

        # Right jittered individual points
        jit = rng.uniform(0.15, 0.30, size=len(vals))
        ax.scatter(
            idx + jit, vals, s=16, facecolor=col, edgecolor='white',
            linewidth=0.35, alpha=0.68, zorder=3,
        )

    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, fontsize=11.5)
    ax.set_xlim(-0.52, len(labels) - 0.52)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.grid(axis='y', ls='--', lw=0.5, alpha=0.28)


def fmt_sci_p(p: float) -> str:
    if p < 1e-3:
        exp = int(np.floor(np.log10(p)))
        mant = p / (10.0 ** exp)
        return rf'$P = {mant:.1f} \times 10^{{{exp}}}$'
    return rf'$P = {p:.3f}$'


def main():
    iw = np.load(SD_SCRATCH / 'iowa_sitedeconf_inputs.npz', allow_pickle=False)
    ids = pd.Index(iw['ids'].astype(str))
    y = iw['labels'].astype(np.float64)
    age = (iw['demo'][:, 0].astype(np.float64) - 65.0) / 10.0
    sex = iw['demo'][:, 1].astype(np.float64)
    X_des = np.column_stack([np.ones(len(y)), y, age, sex])

    raw24 = iw['raw24_parts'][:, 0, :].astype(np.float64)
    sd24 = iw['z24_parts'][:, 0, :].astype(np.float64)
    z128 = iw['x128'][:, 0, 2:].astype(np.float64)
    w24 = iw['z24_windows'].astype(np.float64)
    w24_std = w24.std(axis=1)

    feat128 = json.loads((SD_SCRATCH / 'fusion128_sitedeconf' / 'refit' / 'model.json').read_text(encoding='utf-8'))['features']
    part_df = pd.read_csv(PARTICIPANTS, sep='\t').set_index('participant_id')
    raw_pids = ids.astype(str).str.replace('^ds004584:', '', regex=True)
    moca_all = part_df.loc[raw_pids, 'MOCA'].to_numpy(dtype=np.float64)

    # Cached 50-fold OOF MIL attention weights
    mil_cache = np.load(SD_SCRATCH / 'iowa_sitedeconf_mil_oof_attention.npz', allow_pickle=False)
    r_attn_norm = mil_cache['r_attn_norm'].astype(np.float64)
    win_norm = np.linalg.norm(w24, axis=2)  # (138, 50)
    mean_norm = win_norm.mean(axis=1)

    # --- Panel (a) stats: HC3 adjusted d & 95% CI for Raw24 vs DeNQR 24D ---
    dr24, cir24, _, qr24 = hc3_effect_ci(X_des, raw24)
    dz24, ciz24, _, qz24 = hc3_effect_ci(X_des, sd24)
    sig_idx = np.flatnonzero(qz24 < 0.05)
    # Sort from most negative to most positive DeNQR effect size
    sig_idx = sig_idx[np.argsort(dz24[sig_idx])]
    sd_only_mask = (qr24[sig_idx] >= 0.05) & (qz24[sig_idx] < 0.05)

    # --- Panel (b) stats: Latent-Physiology-MoCA correlation matrix ---
    dom_vecs = []
    for bnd in BANDS:
        pidx = [k for k, f in enumerate(feat128) if f.startswith('log10_uV2_') and f.endswith(f'_{bnd}')]
        dom_vecs.append(z128[:, pidx].mean(axis=1))
    for bnd in BANDS:
        cidx = [k for k, f in enumerate(feat128) if f.startswith(f'dbsq_wpli__{bnd}__')]
        dom_vecs.append(z128[:, cidx].mean(axis=1))
    dom_mat = np.column_stack(dom_vecs)

    latent_specs = [
        ('PC1', sd24[:, 0]),
        ('PC18', sd24[:, 17]),
        ('PC15', sd24[:, 14]),
        ('PC14', sd24[:, 13]),
        ('PC9', sd24[:, 8]),
        ('PC20', sd24[:, 19]),
        ('PC18 SD', w24_std[:, 17]),
    ]
    corr_mat = np.zeros((len(latent_specs), 9), dtype=np.float64)
    p_mat = np.ones_like(corr_mat)
    pd_m = (y == 1) & np.isfinite(moca_all)
    for ri, (_, vec) in enumerate(latent_specs):
        for cj in range(8):
            corr_mat[ri, cj], p_mat[ri, cj] = pearsonr(vec, dom_mat[:, cj])
        corr_mat[ri, 8], p_mat[ri, 8] = pearsonr(vec[pd_m], moca_all[pd_m])
    # BH-FDR across all 63 correlation tests in Panel (b)
    pf = p_mat.ravel()
    ord_p = np.argsort(pf)
    qf = np.empty_like(pf)
    qf[ord_p] = np.clip(
        np.minimum.accumulate((pf[ord_p] * len(pf) / np.arange(1, len(pf) + 1))[::-1])[::-1],
        0.0, 1.0,
    )
    q_mat = qf.reshape(corr_mat.shape)

    # --- Build 3-panel IEEE TNSRE figure with explicit non-overlapping horizontal margins ---
    fig = plt.figure(figsize=(14.8, 4.35), dpi=300)
    # Explicit subplot rectangles (left, bottom, width, height) guarantee zero label collision
    # and identical vertical alignment of (a), (b), (c) and titles.
    axA = fig.add_axes([0.055, 0.145, 0.215, 0.72])
    axB = fig.add_axes([0.335, 0.145, 0.285, 0.645])
    caxB = fig.add_axes([0.628, 0.195, 0.012, 0.545])
    axC1 = fig.add_axes([0.725, 0.145, 0.112, 0.72])
    axC2 = fig.add_axes([0.882, 0.145, 0.112, 0.72])

    # =========================================================================
    # Panel (a): Paired Diverging Forest Plot (Raw vs DeNQR, 8 FDR PCs)
    # =========================================================================
    y_pos = np.arange(len(sig_idx), dtype=np.float64)
    off = 0.17

    axA.axvline(0, color='#7F8C8D', ls='--', lw=0.95, zorder=1)
    for k, idx_pc in enumerate(sig_idx):
        axA.axhline(k, color='#ECF0F1', lw=0.8, zorder=0)
        is_new = bool(sd_only_mask[k])
        col_z = C_GOLD if is_new else C_HC
        edge_z = C_GOLD_EDGE if is_new else 'white'

        # Raw row (slightly below)
        axA.errorbar(
            dr24[idx_pc], k - off, xerr=cir24[idx_pc],
            fmt='o', ms=5.6, mfc='white', mec=C_RAW, mew=1.25,
            ecolor='#B0BAC5', elinewidth=1.25, capsize=0, zorder=3,
        )
        # DeNQR row (slightly above, crisp CI + uniform circle marker)
        axA.errorbar(
            dz24[idx_pc], k + off, xerr=ciz24[idx_pc],
            fmt='o', ms=7.2, mfc=col_z, mec=edge_z, mew=0.95,
            ecolor=col_z, elinewidth=1.75, capsize=0, zorder=4,
        )

    axA.set_yticks(y_pos)
    axA.set_yticklabels([f'PC{i + 1}' for i in sig_idx], fontsize=11.0, fontweight='bold')
    for k, tick_lbl in enumerate(axA.get_yticklabels()):
        if sd_only_mask[k]:
            tick_lbl.set_color('#8C6018')
    axA.set_xlim(-1.18, 1.18)
    axA.set_xticks([-1.0, -0.5, 0.0, 0.5, 1.0])
    axA.set_ylim(-0.65, len(sig_idx) - 0.30)
    axA.set_xlabel(r'Adjusted effect size $d_{\mathrm{adj}}$ (PD $-$ HC)', fontsize=11.0)
    axA.set_title('Latent effect sizes', fontsize=12.5, fontweight='bold', pad=14)
    axA.spines['top'].set_visible(False)
    axA.spines['right'].set_visible(False)

    leg_a = [
        Line2D([0], [0], marker='o', color='#B0BAC5', lw=1.25, mfc='white', mec=C_RAW, mew=1.2, ms=5.8, label='Raw'),
        Line2D([0], [0], marker='o', color=C_HC, lw=1.6, mfc=C_HC, mec='white', ms=6.8, label='DeNQR (FDR)'),
        Line2D([0], [0], marker='o', color=C_GOLD, lw=1.6, mfc=C_GOLD, mec=C_GOLD_EDGE, ms=6.8, label='DeNQR only'),
    ]
    axA.legend(
        handles=leg_a, loc='upper left', frameon=False, fontsize=9.8,
        handletextpad=0.35, labelspacing=0.28, borderaxespad=0.15,
    )

    # =========================================================================
    # Panel (b): Balloon (Circle-Size-Encoded) Correlation Matrix
    # =========================================================================
    cmap = plt.get_cmap('RdBu_r')
    norm = plt.Normalize(vmin=-0.85, vmax=0.85)

    n_rows, n_cols = corr_mat.shape
    axB.set_xlim(-0.58, n_cols - 0.42)
    axB.set_ylim(n_rows - 0.46, -0.54)
    axB.set_aspect('equal', adjustable='box')

    for r in range(n_rows):
        axB.axhline(r, color='#F0F3F5', lw=0.7, zorder=0)
    for c in range(n_cols):
        axB.axvline(c, color='#F0F3F5', lw=0.7, zorder=0)

    axB.axvline(3.5, color='#5D6D7E', lw=1.0, zorder=1)
    axB.axvline(7.5, color='#2C3E50', lw=1.15, ls='--', zorder=1)
    axB.axhline(5.5, color='#2C3E50', lw=1.0, ls='--', zorder=1)

    for ri in range(n_rows):
        for ci in range(n_cols):
            rv, qv = corr_mat[ri, ci], q_mat[ri, ci]
            is_sig = qv < 0.05
            rad = 0.11 + 0.365 * ((min(abs(rv), 0.85) / 0.85) ** 0.40)
            rad = min(rad, 0.47)
            fc = cmap(norm(rv))
            ec = C_DARK if is_sig else '#CFD6DC'
            lw = 1.15 if is_sig else 0.55
            circ = Circle((ci, ri), radius=rad, facecolor=fc, edgecolor=ec, linewidth=lw, zorder=3)
            axB.add_patch(circ)
            if is_sig:
                tc = 'white' if abs(rv) >= 0.44 else C_DARK
                sign = '+' if rv > 0 else '-'
                txt = f'{sign}.{int(round(abs(rv) * 100)):02d}'
                fs_txt = 8.4 if abs(rv) >= 0.35 else (7.8 if abs(rv) >= 0.24 else 7.4)
                axB.text(ci, ri, txt, ha='center', va='center', fontsize=fs_txt, fontweight='bold', color=tc, zorder=4)

    x_labels = [r'$\delta$', r'$\theta$', r'$\alpha$', r'$\beta$',
                r'$\delta$', r'$\theta$', r'$\alpha$', r'$\beta$', 'MoCA']
    axB.set_xticks(np.arange(n_cols))
    axB.set_xticklabels(x_labels, fontsize=10.8)
    axB.set_yticks(np.arange(n_rows))
    axB.set_yticklabels([x[0] for x in latent_specs], fontsize=10.8)

    for x0, x1, grp_lbl in [(0, 3, 'Power'), (4, 7, 'wPLI')]:
        axB.plot([x0 - 0.35, x1 + 0.35], [-0.66, -0.66], color='#5D6D7E', lw=1.0, clip_on=False)
        axB.text((x0 + x1) / 2.0, -0.78, grp_lbl, ha='center', va='bottom', fontsize=10.5, fontweight='bold', color='#34495E')
    axB.text(8.0, -0.78, 'Cog.', ha='center', va='bottom', fontsize=10.5, fontweight='bold', color='#34495E')

    axB.spines['top'].set_visible(False)
    axB.spines['right'].set_visible(False)
    # Place Panel (b) title aligned cleanly with (a) and (c) titles above Power / wPLI / Cog.
    fig.text(0.478, 0.902, 'Latent–physiology bridge', ha='center', va='bottom', fontsize=12.5, fontweight='bold')

    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cb = fig.colorbar(sm, cax=caxB)
    cb.set_label('Pearson $r$', fontsize=10.8, labelpad=6)
    cb.ax.tick_params(labelsize=9.8)

    # =========================================================================
    # Panel (c): Dual Full-Cohort (HC vs PD) Raincloud Plots (Option C1)
    # =========================================================================
    rng = np.random.default_rng(20261127)
    hc_norm, pd_norm = mean_norm[y == 0], mean_norm[y == 1]
    p_norm = float(mannwhitneyu(pd_norm, hc_norm).pvalue)
    draw_raincloud(axC1, [hc_norm, pd_norm], [C_HC, C_PD], ['HC', 'PD'], rng)
    y_top1 = float(mean_norm.max()) + 0.62
    axC1.plot([0, 0, 1, 1], [y_top1 - 0.16, y_top1, y_top1, y_top1 - 0.16], color=C_DARK, lw=1.0)
    axC1.text(0.5, y_top1 + 0.09, fmt_sci_p(p_norm), ha='center', va='bottom', fontsize=10.0, fontweight='bold', color=C_DARK)
    axC1.set_ylim(float(mean_norm.min()) - 0.45, y_top1 + 0.75)
    axC1.set_ylabel(r'Mean 2s $\|z_t\|_2$', fontsize=11.0)
    axC1.set_title('Dynamic deviation', fontsize=12.0, fontweight='bold', pad=14)

    hc_r, pd_r = r_attn_norm[y == 0], r_attn_norm[y == 1]
    p_r = float(mannwhitneyu(pd_r, hc_r).pvalue)
    p_pd0 = float(wilcoxon(pd_r).pvalue)
    axC2.axhline(0, color='#7F8C8D', ls=':', lw=0.95, zorder=1)
    draw_raincloud(axC2, [hc_r, pd_r], [C_HC, C_PD], ['HC', 'PD'], rng)
    y_top2 = 0.80
    axC2.plot([0, 0, 1, 1], [y_top2 - 0.03, y_top2, y_top2, y_top2 - 0.03], color=C_DARK, lw=1.0)
    axC2.text(0.5, y_top2 + 0.025, fmt_sci_p(p_r), ha='center', va='bottom', fontsize=10.0, fontweight='bold', color=C_DARK)
    axC2.set_ylim(-0.58, 0.94)
    axC2.set_ylabel(r'$r(\alpha_t, \|z_t\|_2)$', fontsize=11.0)
    axC2.set_title('MIL coupling', fontsize=12.0, fontweight='bold', pad=14)

    # Perfectly aligned figure-level panel letters (a), (b), (c)
    for x_lbl, txt_lbl in [(0.012, '(a)'), (0.295, '(b)'), (0.680, '(c)')]:
        fig.text(x_lbl, 0.955, txt_lbl, fontsize=13.5, fontweight='bold', va='top', ha='left')

    stem = 'fig5_deep_normative_interpretability_v2'
    fig.savefig(OUT_DIR / f'{stem}.png', dpi=300, bbox_inches='tight', facecolor='white')
    fig.savefig(OUT_DIR / f'{stem}.pdf', bbox_inches='tight', facecolor='white')
    plt.close(fig)

    print(f'Saved {OUT_DIR / (stem + ".png")} and .pdf')
    print(f'Panel (a): DeNQR FDR sig = {(qz24 < 0.05).sum()}/24 vs Raw = {(qr24 < 0.05).sum()}/24 | DeNQR-only = {[int(i+1) for i in sig_idx[sd_only_mask]]}')
    print(f'Panel (c) left:  HC median={np.median(hc_norm):.2f}, PD median={np.median(pd_norm):.2f}, MWU P={p_norm:.3e}')
    print(f'Panel (c) right: HC median={np.median(hc_r):+.2f}, PD median={np.median(pd_r):+.2f}, MWU P={p_r:.4f}, PD vs 0 Wilcoxon P={p_pd0:.3e}')


if __name__ == '__main__':
    main()
