"""Generate IEEE TNSRE-compliant Figure 4 v3 (Neurophysiological Deviation Atlas):
  fig4_neurophys_deviation_atlas_v3.{png,pdf}

DOES NOT overwrite fig4_neurophys_deviation_atlas or fig4_neurophys_deviation_atlas_v2.
Upgrades vs original:
  - Unified model name 'DeNQR' throughout (replacing SiteDeconf and Dev).
  - Parenthesized IEEE panel labels (a)-(d); concise sentence-case titles without parenthesized metadata.
  - Panel (a): removed gray stat boxes & sample-size labels; kept borderless P values.
  - Panels (b) & (c): concise 'Delta / Theta / Alpha / Beta' titles; removed repeated 'o FDR q<0.05' notes
    (moved to Caption); enlarged regional tick labels.
  - Panel (d): removed '(n = 45)/(n = 93)', removed duplicate 'Median: 6 vs 20', simplified overlap
    topomap titles to 'theta overlap (z > 1.96)' and burden y-label to 'Extreme features (z > 1.96)'.
  - Enlarged typography across all panels for crisp 18.2 cm two-column print legibility.
"""
import json
from pathlib import Path

from denqr.config import load_config, resolve_path

_CFG = load_config()

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import mne
import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde, kurtosis, mannwhitneyu, t as student_t, wilcoxon

SD_DIR = resolve_path(_CFG['paths']['denqr_artifacts_dir'])
BASE = resolve_path(_CFG['paths']['benchmarks_dir'])
SD_OUT = BASE / 'sitedeconf_cnqr'
FIG_DIR = SD_OUT / 'sci_figures'
FIG_DIR.mkdir(parents=True, exist_ok=True)

CH_ORDER = ['Fp1', 'Fp2', 'F7', 'F3', 'Fz', 'F4', 'F8', 'T7', 'C3', 'C4', 'T8', 'P7', 'P3', 'P4', 'P8', 'O1', 'O2']
REG_ORDER = ['Frontal', 'Central', 'Temporal', 'Parietal', 'Occipital']
REG_SHORT = ['Fr', 'Ce', 'Te', 'Pa', 'Oc']
BANDS = ['delta', 'theta', 'alpha', 'beta']

plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial', 'DejaVu Sans'],
    'font.size': 9.8,
    'axes.edgecolor': '#2C3E50',
    'axes.linewidth': 0.9,
    'xtick.major.width': 0.85,
    'ytick.major.width': 0.85,
    'xtick.color': '#222222',
    'ytick.color': '#222222',
    'text.color': '#1C2833',
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
})

C_PRI = '#2B5B84'
C_TEAL = '#4E8C7F'
C_S1 = '#B85D5A'
C_GRAY = '#8E9AA6'

OVERLAP_CMAP = LinearSegmentedColormap.from_list(
    'sci_morandi_overlap',
    ['#F7F9FB', '#E8DFD1', '#DDA888', '#C46C5E', '#8F2D30'],
    N=256,
)


def hc3_stats(X, Y):
    n, p = X.shape
    inv = np.linalg.inv(X.T @ X)
    proj = inv @ X.T
    beta = proj @ Y
    res = Y - X @ beta
    lev = np.sum(X * (X @ inv), axis=1)
    w = proj[1] / (1.0 - lev)
    se = np.sqrt(np.sum((w[:, None] * res) ** 2, axis=0))
    tval = beta[1] / se
    pval = 2.0 * student_t.sf(np.abs(tval), df=n - p)
    res_sd = np.sqrt(np.sum(res ** 2, axis=0) / (n - p))
    d_adj = beta[1] / res_sd
    order = np.argsort(pval)
    q = np.empty_like(pval)
    q[order] = np.clip(
        np.minimum.accumulate((pval[order] * len(pval) / np.arange(1, len(pval) + 1))[::-1])[::-1],
        0.0, 1.0,
    )
    return pval, q, d_adj


def cohens_d_unadj(X, y):
    x1, x0 = X[y == 1], X[y == 0]
    n1, n0 = len(x1), len(x0)
    sp = np.sqrt(((n1 - 1) * x1.var(axis=0, ddof=1) + (n0 - 1) * x0.var(axis=0, ddof=1)) / (n1 + n0 - 2))
    return (x1.mean(axis=0) - x0.mean(axis=0)) / sp


def fmt_p_sci(p: float) -> str:
    if p < 1e-3:
        exp = int(np.floor(np.log10(p)))
        mant = p / (10.0 ** exp)
        return rf'$P = {mant:.1f}\times 10^{{{exp}}}$'
    return rf'$P = {p:.3f}$'


def draw_half_violin(ax, vals, pos, width, color, side='left'):
    kde = gaussian_kde(vals, bw_method=0.38)
    y_grid = np.linspace(max(0.0, vals.min() - 2.0), vals.max() + 3.0, 220)
    dens = kde(y_grid)
    dens = dens / dens.max() * width
    if side == 'left':
        ax.fill_betweenx(y_grid, pos - dens, pos, facecolor=color, alpha=0.28, edgecolor=color, lw=0.9, zorder=2)
    else:
        ax.fill_betweenx(y_grid, pos, pos + dens, facecolor=color, alpha=0.28, edgecolor=color, lw=0.9, zorder=2)


def main():
    iw = np.load(SD_DIR / 'iowa_sitedeconf_inputs.npz', allow_pickle=False)
    y = iw['labels'].astype(int)
    demo = iw['demo'].astype(np.float64)
    raw128 = iw['raw128'][:, 0, :].astype(np.float64)
    z128 = iw['x128'][:, 0, 2:].astype(np.float64)
    feat128 = json.loads((SD_DIR / 'fusion128_sitedeconf' / 'refit' / 'model.json').read_text(encoding='utf-8'))['features']

    X_des = np.column_stack([np.ones(len(y)), y, demo[:, 0], demo[:, 1]])
    _, q_c, d_c = hc3_stats(X_des, z128)

    hc_mask = (y == 0)
    pd_mask = (y == 1)
    kurt_raw = np.abs(kurtosis(raw128[hc_mask], axis=0, fisher=True, bias=True))
    kurt_dev = np.abs(kurtosis(z128[hc_mask], axis=0, fisher=True, bias=True))
    p_kurt = float(wilcoxon(kurt_raw, kurt_dev).pvalue)

    abs_d_raw = np.abs(cohens_d_unadj(raw128, y))
    abs_d_dev = np.abs(cohens_d_unadj(z128, y))
    delta_d = abs_d_dev - abs_d_raw
    p_delta_all = float(wilcoxon(abs_d_dev, abs_d_raw).pvalue)

    band_groups = [
        ('Beta',  [i for i, f in enumerate(feat128) if f.startswith('log10_uV2_') and f.endswith('_beta')],  '#4E8C7F'),
        ('Alpha', [i for i, f in enumerate(feat128) if f.startswith('log10_uV2_') and f.endswith('_alpha')], '#3B73A5'),
        ('Theta', [i for i, f in enumerate(feat128) if f.startswith('log10_uV2_') and f.endswith('_theta')], '#B85D5A'),
        ('Delta', [i for i, f in enumerate(feat128) if f.startswith('log10_uV2_') and f.endswith('_delta')], '#9E7BB5'),
        ('wPLI',  [i for i, f in enumerate(feat128) if f.startswith('dbsq_wpli__')],                         '#8E9AA6'),
    ]

    montage = mne.channels.make_standard_montage('standard_1020')
    info = mne.create_info(CH_ORDER, sfreq=200.0, ch_types='eeg')
    info.set_montage(montage)

    fig = plt.figure(figsize=(13.8, 7.95), dpi=300, facecolor='white')
    gs_outer = fig.add_gridspec(2, 1, height_ratios=[1.05, 1.05], hspace=0.36)
    gs_top = gs_outer[0].subgridspec(1, 5, width_ratios=[1.28, 0.06, 1.08, 0.16, 1.12], wspace=0.05)

    # =========================================================================
    # Panel (a): Tail calibration & Effect-size gain
    # =========================================================================
    gs_a = gs_top[0, 0].subgridspec(2, 1, height_ratios=[0.90, 1.16], hspace=0.60)
    rng_a = np.random.default_rng(20261125)

    axA1 = fig.add_subplot(gs_a[0, 0])
    axA1.set_xscale('function', functions=(np.log1p, np.expm1))
    axA1.axvline(0.0, color='#95A5A6', lw=0.8, ls=':', zorder=0)

    is_pow_128 = np.array([f.startswith('log10_uV2_') for f in feat128], dtype=bool)
    is_wpli_128 = ~is_pow_128
    for yp, vals_k in [(1.0, kurt_raw), (0.0, kurt_dev)]:
        axA1.boxplot(
            [vals_k], positions=[yp], vert=False, widths=0.48,
            patch_artist=True, showfliers=False, zorder=2,
            boxprops=dict(facecolor='#EEF1F4', edgecolor='#566573', lw=1.0, alpha=0.72),
            medianprops=dict(color='#111111', lw=1.8),
            whiskerprops=dict(color='#566573', lw=0.9),
            capprops=dict(color='#566573', lw=0.9),
        )
        jit_p = yp + rng_a.uniform(-0.16, 0.16, size=int(is_pow_128.sum()))
        jit_w = yp + rng_a.uniform(-0.16, 0.16, size=int(is_wpli_128.sum()))
        axA1.scatter(vals_k[is_pow_128], jit_p, s=12, color=C_PRI, edgecolors='white', lw=0.25, alpha=0.78, zorder=3)
        axA1.scatter(vals_k[is_wpli_128], jit_w, s=12, color=C_S1, edgecolors='white', lw=0.25, alpha=0.78, zorder=3.2)

    axA1.set_yticks([1.0, 0.0])
    axA1.set_yticklabels(['Raw', 'DeNQR'], fontsize=9.8)
    axA1.get_yticklabels()[1].set_fontweight('bold')
    axA1.get_yticklabels()[1].set_color(C_PRI)
    axA1.set_xlim(-0.02, 16.8)
    axA1.set_xticks([0, 0.5, 1, 2, 5, 10])
    axA1.set_xticklabels(['0', '0.5', '1', '2', '5', '10'], fontsize=8.8)
    axA1.set_ylim(-0.55, 1.56)
    axA1.set_xlabel('|Excess kurtosis|', fontsize=9.6, labelpad=3)
    axA1.set_title('Tail calibration', fontsize=10.8, fontweight='bold', pad=6, loc='left')
    leg_a1 = [
        Line2D([0], [0], marker='o', color='none', markerfacecolor=C_PRI, markeredgecolor='white',
               markeredgewidth=0.3, markersize=5.6, label='Power'),
        Line2D([0], [0], marker='o', color='none', markerfacecolor=C_S1, markeredgecolor='white',
               markeredgewidth=0.3, markersize=5.6, label='wPLI'),
    ]
    axA1.legend(
        handles=leg_a1, loc='upper right', bbox_to_anchor=(1.02, 1.28),
        ncol=2, frameon=False, fontsize=8.4, handletextpad=0.22, columnspacing=0.75,
    )
    axA1.text(
        0.99, 0.08, fmt_p_sci(p_kurt),
        transform=axA1.transAxes, ha='right', va='bottom', fontsize=8.8, fontweight='bold', color='#1C2833',
    )
    axA1.text(-0.22, 1.24, '(a)', transform=axA1.transAxes, fontsize=12.6, fontweight='bold', va='top')
    axA1.spines['top'].set_visible(False)
    axA1.spines['right'].set_visible(False)
    axA1.grid(axis='x', ls='--', lw=0.45, alpha=0.30)

    axA2 = fig.add_subplot(gs_a[1, 0])
    axA2.axhline(0.0, color='#666666', lw=0.85, ls='--', zorder=1)

    x_g = np.arange(len(band_groups))
    for gi, (gname, gidx, gcol) in enumerate(band_groups):
        dg = delta_d[gidx]
        gmean = float(dg.mean())
        gsem = float(dg.std(ddof=1) / np.sqrt(len(dg)))
        gp = float(wilcoxon(abs_d_dev[gidx], abs_d_raw[gidx]).pvalue)
        gstar = '***' if gp < 1e-3 else ('**' if gp < 0.01 else ('*' if gp < 0.05 else ''))

        axA2.bar(gi, gmean, width=0.58, color=gcol, alpha=0.34, edgecolor=gcol, lw=1.05, zorder=2)
        jit_g = gi + rng_a.uniform(-0.18, 0.18, size=len(dg))
        axA2.scatter(
            jit_g, dg, s=13.0 if len(dg) < 30 else 9.0, color=gcol,
            edgecolors='white', lw=0.25, alpha=0.78 if len(dg) < 30 else 0.56, zorder=3,
        )
        axA2.errorbar(
            gi, gmean, yerr=1.96 * gsem, fmt='o', color='#1C2833',
            markersize=3.6, elinewidth=1.15, capsize=2.6, capthick=0.95, zorder=5,
        )
        if gstar:
            y_star = max(float(dg.max()), gmean + 1.96 * gsem) + 0.012
            axA2.text(gi, y_star, gstar, ha='center', va='bottom', fontsize=9.4, fontweight='bold', color='#8E3534')

    axA2.set_xticks(x_g)
    axA2.set_xticklabels([g[0] for g in band_groups], fontsize=9.4)
    axA2.set_xlim(-0.58, len(band_groups) - 0.42)
    axA2.set_ylim(-0.125, 0.250)
    axA2.set_yticks([-0.10, 0.00, 0.10, 0.20])
    axA2.tick_params(axis='y', labelsize=8.8)
    axA2.set_ylabel(r'$\Delta |d|$ (DeNQR $-$ Raw)', fontsize=9.4, labelpad=3)
    axA2.set_title('Effect-size gain', fontsize=10.8, fontweight='bold', pad=6, loc='left')
    axA2.text(
        0.99, 0.96, fmt_p_sci(p_delta_all),
        transform=axA2.transAxes, ha='right', va='top', fontsize=8.8, fontweight='bold', color='#1C2833',
    )
    axA2.spines['top'].set_visible(False)
    axA2.spines['right'].set_visible(False)
    axA2.grid(axis='y', ls='--', lw=0.45, alpha=0.30)

    # =========================================================================
    # Panel (b): 2x2 Scalp Topomaps (concise Delta / Theta / Alpha / Beta)
    # =========================================================================
    gs_b = gs_top[0, 2].subgridspec(2, 2, wspace=0.05, hspace=0.22)
    band_titles = [('delta', 'Delta'), ('theta', 'Theta'), ('alpha', 'Alpha'), ('beta', 'Beta')]
    vlim = 1.08
    im_ref = None
    top_axes = []
    for k, (bnd, btitle) in enumerate(band_titles):
        ax_t = fig.add_subplot(gs_b[k // 2, k % 2])
        top_axes.append(ax_t)
        vals = np.array([d_c[feat128.index(f'log10_uV2_{ch}_{bnd}')] for ch in CH_ORDER], dtype=np.float64)
        mask = np.array([q_c[feat128.index(f'log10_uV2_{ch}_{bnd}')] < 0.05 for ch in CH_ORDER], dtype=bool)
        im_ref, _ = mne.viz.plot_topomap(
            vals, info, axes=ax_t, show=False, cmap='RdBu_r', vlim=(-vlim, vlim),
            contours=4, extrapolate='head', sphere=(0.0, 0.0, 0.0, 0.095),
            mask=mask, mask_params=dict(marker='o', markerfacecolor='white', markeredgecolor='#111111', markersize=4.4, markeredgewidth=0.85),
        )
        ax_t.set_title(btitle, fontsize=10.2, fontweight='bold', pad=3.5)
    top_axes[0].text(-0.24, 1.18, '(b)', transform=top_axes[0].transAxes, fontsize=12.6, fontweight='bold', va='top')
    cbar_b = fig.colorbar(im_ref, ax=top_axes, fraction=0.044, pad=0.04, shrink=0.82)
    cbar_b.set_label(r'$d_{\mathrm{adj}}$', fontsize=9.8)
    cbar_b.ax.tick_params(labelsize=8.6)

    # =========================================================================
    # Panel (c): 2x2 Regional wPLI Triangular Matrices
    # =========================================================================
    gs_c = gs_top[0, 4].subgridspec(2, 2, wspace=0.28, hspace=0.44)
    reg_idx = {r: i for i, r in enumerate([x.lower() for x in REG_ORDER])}
    conn_axes = []
    for k, (bnd, btitle) in enumerate(band_titles):
        ax_m = fig.add_subplot(gs_c[k // 2, k % 2])
        conn_axes.append(ax_m)
        mat = np.full((5, 5), np.nan)
        sig_mat = np.zeros((5, 5), dtype=bool)
        for j, fname in enumerate(feat128):
            if fname.startswith(f'dbsq_wpli__{bnd}__'):
                _, _, r1, r2 = fname.split('__')
                i1, i2 = reg_idx[r1], reg_idx[r2]
                ii, jj = max(i1, i2), min(i1, i2)
                mat[ii, jj] = d_c[j]
                sig_mat[ii, jj] = q_c[j] < 0.05
        im_m = ax_m.imshow(mat, cmap='RdBu_r', vmin=-0.65, vmax=0.65, aspect='equal')
        for r_i in range(5):
            for c_j in range(r_i + 1):
                if sig_mat[r_i, c_j]:
                    ax_m.scatter([c_j], [r_i], s=30, facecolor='white', edgecolor='#111111', lw=0.95, zorder=4)
        ax_m.set_xticks(np.arange(5))
        ax_m.set_xticklabels(REG_SHORT, fontsize=8.4)
        ax_m.set_yticks(np.arange(5))
        ax_m.set_yticklabels(REG_SHORT, fontsize=8.4)
        ax_m.set_title(f'wPLI {btitle}', fontsize=10.0, fontweight='bold', pad=3.5)
        ax_m.spines['top'].set_visible(False)
        ax_m.spines['right'].set_visible(False)
    conn_axes[0].text(-0.38, 1.18, '(c)', transform=conn_axes[0].transAxes, fontsize=12.6, fontweight='bold', va='top')
    cbar_c = fig.colorbar(im_m, ax=conn_axes, fraction=0.044, pad=0.04, shrink=0.82)
    cbar_c.set_label(r'wPLI $d_{\mathrm{adj}}$', fontsize=9.8)
    cbar_c.ax.tick_params(labelsize=8.6)

    # =========================================================================
    # Panel (d): Full-Cohort Deviation Profiles, Overlap Maps & Burden
    # =========================================================================
    pow_idx = [[k for k, f in enumerate(feat128) if f.startswith('log10_uV2_') and f.endswith(f'_{bnd}')] for bnd in BANDS]
    con_idx = [[k for k, f in enumerate(feat128) if f.startswith(f'dbsq_wpli__{bnd}__')] for bnd in BANDS]
    dom_labels = [r'P-$\delta$', r'P-$\theta$', r'P-$\alpha$', r'P-$\beta$', r'C-$\delta$', r'C-$\theta$', r'C-$\alpha$', r'C-$\beta$']

    gs_bot = gs_outer[1].subgridspec(1, 2, width_ratios=[2.36, 0.92], wspace=0.28)
    gs_d_left = gs_bot[0, 0].subgridspec(1, 3, width_ratios=[1.12, 1.12, 0.06], wspace=0.18)
    rng_d = np.random.default_rng(20261126)

    dom_mat = np.column_stack([z128[:, ix].mean(axis=1) for ix in (pow_idx + con_idx)])
    th_idx = [feat128.index(f'log10_uV2_{ch}_theta') for ch in CH_ORDER]
    ov_hc = 100.0 * (z128[hc_mask][:, th_idx] > 1.96).mean(axis=0)
    ov_pd = 100.0 * (z128[pd_mask][:, th_idx] > 1.96).mean(axis=0)

    grp_specs = [
        (0, 'HC', hc_mask, C_PRI, ov_hc),
        (1, 'PD', pd_mask, C_S1,  ov_pd),
    ]

    im_ov_ref = None
    for col_i, gtitle, gmask, gcol, ov_vals in grp_specs:
        gs_col = gs_d_left[0, col_i].subgridspec(2, 1, height_ratios=[1.16, 0.94], hspace=0.42)
        ax_prof = fig.add_subplot(gs_col[0, 0])
        ax_map = fig.add_subplot(gs_col[1, 0])

        sub_dom = dom_mat[gmask]
        means = sub_dom.mean(axis=0)
        ci95 = 1.96 * sub_dom.std(axis=0, ddof=1) / np.sqrt(sub_dom.shape[0])

        ax_prof.axhspan(-1.96, 1.96, color='#EAECEE', alpha=0.68, zorder=0)
        ax_prof.axhline(0, color='#666666', ls='--', lw=0.75, zorder=1)
        ax_prof.axvline(3.5, color='#999999', ls=':', lw=0.85, zorder=1)
        ax_prof.bar(np.arange(8), means, width=0.56, color=gcol, alpha=0.28, edgecolor=gcol, lw=0.8, zorder=2)

        for di in range(8):
            jit = di + rng_d.uniform(-0.22, 0.22, size=sub_dom.shape[0])
            ax_prof.scatter(
                jit, sub_dom[:, di],
                s=8.0 if sub_dom.shape[0] > 60 else 9.5,
                color=gcol, alpha=0.28 if sub_dom.shape[0] > 60 else 0.36,
                edgecolors='none', zorder=3,
            )
        ax_prof.errorbar(
            np.arange(8), means, yerr=ci95,
            fmt='o', color='#1C2833', markerfacecolor=gcol, markeredgecolor='#111111',
            markeredgewidth=0.8, markersize=4.8, ecolor='#111111',
            elinewidth=1.2, capsize=2.5, capthick=1.0, zorder=5,
        )

        ax_prof.set_xticks(np.arange(8))
        ax_prof.set_xticklabels(dom_labels, fontsize=8.6)
        ax_prof.set_xlim(-0.62, 7.62)
        ax_prof.set_ylim(-3.55, 4.45)
        ax_prof.set_yticks([-2, 0, 2, 4])
        ax_prof.tick_params(axis='y', labelsize=8.8)
        if col_i == 0:
            ax_prof.set_ylabel('DeNQR z-score', fontsize=9.8, fontweight='bold')
            ax_prof.text(-0.21, 1.22, '(d)', transform=ax_prof.transAxes, fontsize=12.6, fontweight='bold', va='top')
            leg_d = [
                Line2D([0], [0], marker='o', color='none', markerfacecolor=C_PRI, alpha=0.45, markersize=4.4, label='Subjects'),
                Line2D([0], [0], marker='o', color='#111111', markerfacecolor=C_PRI, markeredgecolor='#111111',
                       markersize=4.6, lw=1.05, label='Mean ± 95% CI'),
                Patch(facecolor='#EAECEE', edgecolor='none', label='±1.96 ref'),
            ]
            ax_prof.legend(
                handles=leg_d, loc='upper left', ncol=3, frameon=False,
                fontsize=7.6, handlelength=1.1, columnspacing=0.65, handletextpad=0.28,
            )
        ax_prof.set_title(gtitle, fontsize=10.6, fontweight='bold', color=gcol, pad=6)
        ax_prof.spines['top'].set_visible(False)
        ax_prof.spines['right'].set_visible(False)

        im_ov_ref, _ = mne.viz.plot_topomap(
            ov_vals, info, axes=ax_map, show=False, cmap=OVERLAP_CMAP, vlim=(0.0, 52.0),
            contours=4, extrapolate='head', sphere=(0.0, 0.0, 0.0, 0.095),
            sensors=True,
        )
        ax_map.set_title(r'$\theta$ overlap ($z > 1.96$)', fontsize=9.2, fontweight='bold', pad=3.5)

    gs_cb_d = gs_d_left[0, 2].subgridspec(2, 1, height_ratios=[1.16, 0.94], hspace=0.42)
    cax_ov = fig.add_subplot(gs_cb_d[1, 0])
    cb_ov = fig.colorbar(im_ov_ref, cax=cax_ov, ticks=[0, 10, 20, 30, 40, 50])
    cb_ov.set_label('% subjects', fontsize=8.8, labelpad=3)
    cb_ov.ax.tick_params(labelsize=8.2)

    # Right column: Individual deviation burden (no duplicate 'Median: 6 vs 20')
    ax_bur = fig.add_subplot(gs_bot[0, 1])
    burden = (z128 > 1.96).sum(axis=1)
    b_hc = burden[hc_mask]
    b_pd = burden[pd_mask]
    _, p_bur = mannwhitneyu(b_pd, b_hc, alternative='two-sided')

    for pos_b, vals_b, col_b in [(0.0, b_hc, C_PRI), (1.0, b_pd, C_S1)]:
        draw_half_violin(ax_bur, vals_b, pos_b - 0.05, width=0.28, color=col_b, side='left')
        ax_bur.boxplot(
            [vals_b], positions=[pos_b], widths=0.14, patch_artist=True, showfliers=False, zorder=4,
            boxprops=dict(facecolor='white', edgecolor=col_b, lw=1.1),
            medianprops=dict(color='#111111', lw=1.8),
            whiskerprops=dict(color=col_b, lw=1.0),
            capprops=dict(color=col_b, lw=1.0),
        )
        jit_b = pos_b + 0.13 + rng_d.uniform(-0.075, 0.095, size=len(vals_b))
        ax_bur.scatter(
            jit_b, vals_b, s=13.0 if len(vals_b) < 60 else 10.5,
            color=col_b, alpha=0.58, edgecolors='white', lw=0.25, zorder=3,
        )
        ax_bur.text(
            pos_b - 0.045, float(np.median(vals_b)), f'{int(round(np.median(vals_b)))}',
            ha='right', va='center', fontsize=8.8, fontweight='bold', color='#111111',
            bbox=dict(boxstyle='round,pad=0.14', fc='white', ec='none', alpha=0.84),
            zorder=6,
        )

    y_brk = 66.5
    ax_bur.plot([0.0, 0.0, 1.0, 1.0], [y_brk - 2.0, y_brk, y_brk, y_brk - 2.0], color='#2C3E50', lw=1.0)
    ax_bur.text(0.5, y_brk + 1.5, fmt_p_sci(p_bur), ha='center', va='bottom', fontsize=9.2, fontweight='bold', color='#1C2833')

    ax_bur.set_xticks([0.0, 1.0])
    ax_bur.set_xticklabels(['HC', 'PD'], fontsize=10.2)
    ax_bur.set_xlim(-0.46, 1.44)
    ax_bur.set_ylim(-2.5, 75.5)
    ax_bur.set_yticks([0, 20, 40, 60])
    ax_bur.tick_params(axis='y', labelsize=8.8)
    ax_bur.set_ylabel(r'Extreme features ($z > 1.96$)', fontsize=9.8, fontweight='bold', labelpad=3)
    ax_bur.set_title('Individual deviation burden', fontsize=10.6, fontweight='bold', pad=6)
    ax_bur.spines['top'].set_visible(False)
    ax_bur.spines['right'].set_visible(False)
    ax_bur.grid(axis='y', ls='--', lw=0.45, alpha=0.30)

    stem = 'fig4_neurophys_deviation_atlas_v3'
    fig.savefig(FIG_DIR / f'{stem}.png', dpi=300, bbox_inches='tight', facecolor='white')
    fig.savefig(FIG_DIR / f'{stem}.pdf', bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f'Saved (originals untouched):\n  {FIG_DIR / (stem + ".png")}\n  {FIG_DIR / (stem + ".pdf")}')


if __name__ == '__main__':
    main()
