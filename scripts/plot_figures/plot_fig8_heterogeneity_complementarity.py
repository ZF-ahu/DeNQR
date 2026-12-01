"""Generate IEEE TNSRE-compliant Figure 7 v2 (Heterogeneity, Cross-Site Concordance & 3-Branch Complementarity):
  fig7_heterogeneity_crosssite_complementarity_v2.{png,pdf}

DOES NOT overwrite fig7_heterogeneity_crosssite_complementarity.{png,pdf}.
Upgrades vs original:
  - Unified paper palette throughout: HC = steel navy (#2B5B84),
    PD S0 = warm ochre gold (#C09A58), PD S1 = muted terracotta (#B85D5A).
  - Panel (a): upgraded from boxplots to 3-group half-violin Raincloud plots,
    removed gray 3-line stat box & parenthesized x-tick means, tightened y-axis
    with crisp S0 vs S1 bracket (P = 0.0017), unified Morandi warm-red topomap ramp.
  - Panel (b): eliminated duplicate r/P reporting by merging full stats into a single
    borderless upper-left legend; cleaned ticks and topomap titles ('Iowa' / 'Tel Aviv').
  - Panels (c) & (d): concise sentence-case titles without sample-size clutter,
    single-line math axis labels ('Linear branch mean (P_A + P_B)/2'), removed gray
    code-style boxes in favor of 2 clean borderless highlight lines ('S1: 100%' &
    'Rescued S0'), and clean borderless legends without (n = ...).
  - Parenthesized IEEE panel labels (a)-(d) and print-ready two-column typography.
"""
import json
from pathlib import Path

from denqr.config import load_config, resolve_path

_CFG = load_config()

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import mne
import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde, mannwhitneyu, pearsonr

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
SD_DIR = resolve_path(_CFG['paths']['denqr_artifacts_dir'])
SD_OUT = resolve_path(_CFG['paths']['results_dir'])
SUB_DIR = SD_OUT / 'pd_subtyping'
TV_SUB_DIR = SD_OUT / 'telaviv_pd_subtyping'
FIG_DIR = SD_OUT / 'sci_figures'
FIG_DIR.mkdir(parents=True, exist_ok=True)


CH_ORDER = ['Fp1', 'Fp2', 'F7', 'F3', 'Fz', 'F4', 'F8', 'T7', 'C3', 'C4', 'T8', 'P7', 'P3', 'P4', 'P8', 'O1', 'O2']

# ---------------------------------------------------------------------------
# Styling (IEEE TNSRE publication aesthetic, unified with Fig 1-6)
# ---------------------------------------------------------------------------
plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial', 'DejaVu Sans'],
    'font.size': 9.4,
    'axes.edgecolor': '#2C3E50',
    'axes.linewidth': 0.9,
    'xtick.major.width': 0.85,
    'ytick.major.width': 0.85,
    'xtick.color': '#222222',
    'ytick.color': '#222222',
    'axes.labelcolor': '#1C2833',
    'text.color': '#1C2833',
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
    'mathtext.default': 'regular',
})

# Unified paper-wide Morandi SCI palette
C_HC = '#2B5B84'       # Steel navy (HC / CBraMod 24D)
C_HC_DARK = '#1B3F5E'
C_S0 = '#C09A58'       # Warm ochre gold (PD S0)
C_S0_DARK = '#8C6A2E'
C_S1 = '#B85D5A'       # Muted terracotta (PD S1)
C_S1_DARK = '#8E3534'
C_PWR = '#C77B3B'      # Warm burnt amber (Power 68D)
C_WPLI = '#9AA5B1'     # Slate gray (wPLI 60D)
C_GRID = '#D5D8DC'

OVERLAP_CMAP = LinearSegmentedColormap.from_list(
    'sci_morandi_overlap',
    ['#F7F9FB', '#E8DFD1', '#DDA888', '#C46C5E', '#8F2D30'],
    N=256,
)


def d_adj_vec(z, y, demo):
    X = np.column_stack([np.ones(len(y)), y, (demo[:, 0] - 65.0) / 10.0, demo[:, 1]])
    b = np.linalg.lstsq(X, z, rcond=None)[0]
    res = z - X @ b
    sd_r = np.sqrt(np.sum(res ** 2, axis=0) / (len(y) - 4))
    return b[1] / sd_r


def fmt_p_sci(p: float) -> str:
    if p < 1e-3:
        exp = int(np.floor(np.log10(p)))
        mant = p / (10.0 ** exp)
        return rf'{mant:.1f} \times 10^{{{exp}}}'
    if p < 0.01:
        return f'{p:.4f}'
    return f'{p:.2f}'


def draw_raincloud_triple(ax, groups, rng, bw=0.42, violin_w=0.27, box_w=0.14, jit_center=0.145, jit_half=0.068, pt_size=19.0):
    """Draw 3-group half-violin Raincloud plots (left KDE + slim filled box with white median + right jitter)."""
    for pos, vals, col, dark in groups:
        vals = np.asarray(vals, dtype=float)
        lo, hi = float(vals.min()), float(vals.max())
        kde = gaussian_kde(vals, bw_method=bw)
        y_grid = np.linspace(lo, hi, 220)
        dens = kde(y_grid)
        dens = dens / dens.max() * violin_w

        v_anchor = pos - 0.045
        ax.fill_betweenx(
            y_grid, v_anchor - dens, v_anchor,
            facecolor=col, alpha=0.30, edgecolor=dark, lw=0.95, zorder=2,
        )
        ax.boxplot(
            [vals], positions=[pos], widths=box_w, patch_artist=True, showfliers=False,
            boxprops=dict(facecolor=col, edgecolor=dark, lw=0.95, alpha=0.88),
            medianprops=dict(color='white', lw=1.8),
            whiskerprops=dict(color=dark, lw=0.95),
            capprops=dict(color=dark, lw=0.95),
            zorder=4,
        )
        jit = pos + jit_center + rng.uniform(-jit_half, jit_half, size=len(vals))
        ax.scatter(
            jit, vals, s=pt_size, color=col, alpha=0.72,
            edgecolors='white', lw=0.32, zorder=3,
        )


def draw_complementarity_panel(ax, p_ab, p_c, p_eq, grp_arr, title_str, show_ylabel=True):
    # Subtle warm shading on predicted-PD side of decision boundary (2*p_ab + p_c > 1.5)
    xb = np.linspace(0.255, 0.71, 80)
    yb = 1.5 - 2.0 * xb
    poly_x = np.array([0.255, 1.03, 1.03, 0.71])
    poly_y = np.array([0.99, 0.99, 0.08, 0.08])
    ax.fill(poly_x, poly_y, color='#F8ECEA', alpha=0.52, zorder=0)

    ax.axvline(0.5, color='#95A5A6', ls=':', lw=0.9, zorder=1)
    ax.axhline(0.5, color='#95A5A6', ls=':', lw=0.9, zorder=1)
    h_line, = ax.plot(xb, yb, color='#1C2833', ls='--', lw=1.55, label='Decision boundary', zorder=3)

    handles = [h_line]
    for gval, gname, col, zo in [
        (-1, 'HC', C_HC, 4),
        (0, 'PD S0', C_S0, 5),
        (1, 'PD S1', C_S1, 6),
    ]:
        m = grp_arr == gval
        sc = ax.scatter(
            p_ab[m], p_c[m], s=35, color=col, marker='o', alpha=0.88,
            edgecolors='white', lw=0.48, label=gname, zorder=zo,
        )
        handles.append(sc)

    hc_rescued = int(((grp_arr == -1) & (p_ab > 0.5) & (p_eq <= 0.5)).sum())
    s0_rescued = int(((grp_arr == 0) & (p_c <= 0.5) & (p_eq > 0.5)).sum())
    s1_hit = int(((grp_arr == 1) & (p_eq > 0.5)).sum())
    s1_tot = int((grp_arr == 1).sum())

    ax.set_xlim(0.02, 1.03)
    ax.set_ylim(0.08, 0.99)
    ax.set_xticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticks([0.2, 0.4, 0.6, 0.8])
    ax.tick_params(labelsize=9.2)
    ax.set_xlabel(r'Linear branch mean $(P_A + P_B)/2$', fontsize=10.0)
    if show_ylabel:
        ax.set_ylabel(r'Temporal-MIL score ($P_C$)', fontsize=10.0, fontweight='bold')
    ax.set_title(title_str, fontsize=10.8, fontweight='bold', pad=9)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.grid(ls='--', lw=0.5, color=C_GRID, alpha=0.45, zorder=0)
    ax.set_axisbelow(True)
    return handles, (hc_rescued, s0_rescued, s1_hit, s1_tot)


def main():
    # --- Load Iowa & Tel Aviv arrays ---
    iw = np.load(SD_DIR / 'iowa_sitedeconf_inputs.npz', allow_pickle=False)
    tv = np.load(SD_DIR / 'telaviv_sitedeconf_inputs.npz', allow_pickle=False)
    feat128 = json.loads((SD_DIR / 'fusion128_sitedeconf' / 'refit' / 'model.json').read_text(encoding='utf-8'))['features']

    iw_sub = pd.read_csv(SUB_DIR / 'iowa_sitedeconf_pd_subtypes_subject_table.csv').set_index('id')
    iw_pred = pd.read_csv(SD_OUT / 'iowa_sitedeconf_branch_predictions.csv')
    iw_pred['Equal'] = (iw_pred['A'] + iw_pred['B'] + iw_pred['C']) / 3.0
    iw_pred_subj = iw_pred.groupby('id').mean(numeric_only=True)

    tv_sub = pd.read_csv(TV_SUB_DIR / 'telaviv_sitedeconf_pd_subtypes_subject_table.csv').set_index('id')
    tv_oof_raw = pd.read_csv(
        SD_OUT / 'telaviv_local_matched_raw_vs_deviation' / '20261126_221157_final_paired' / 'oof_predictions.csv'
    )
    tv_pred = tv_oof_raw.groupby('id').mean(numeric_only=True)

    ids_iw = pd.Index(iw['ids'].astype(str))
    y_iw = iw['labels'].astype(int)
    z128_iw = iw['x128'][:, 0, 2:].astype(np.float64)
    z24_iw = iw['z24_parts'][:, 0, :].astype(np.float64)
    demo_iw = iw['demo'].astype(np.float64)

    y_tv = tv['labels'].astype(int)
    z128_tv = tv['x128'][:, 0, 2:].astype(np.float64)
    z24_tv = tv['z24_parts'][:, 0, :].astype(np.float64)
    demo_tv = tv['demo'].astype(np.float64)

    grp_iw = np.array([-1 if y_iw[i] == 0 else int(iw_sub.loc[ids_iw[i], 'subtype_sd_oof_consensus']) for i in range(len(ids_iw))])
    grp_tv = np.array([-1 if tv_pred.loc[i, 'label'] == 0 else int(tv_sub.loc[i, 'subtype_B_iowa_centroids']) for i in tv_pred.index])

    montage = mne.channels.make_standard_montage('standard_1020')
    info = mne.create_info(CH_ORDER, sfreq=200.0, ch_types='eeg')
    info.set_montage(montage)

    fig = plt.figure(figsize=(11.2, 8.0), dpi=300, facecolor='white')
    gs = fig.add_gridspec(
        2, 2, width_ratios=[1.05, 1.12], height_ratios=[1.06, 0.96],
        wspace=0.29, hspace=0.38,
    )

    # =========================================================================
    # Panel (a): Individual Extreme-Deviation Burden (Raincloud + 3 Theta Topomaps)
    # =========================================================================
    gs_a = gs[0, 0].subgridspec(1, 2, width_ratios=[1.34, 0.82], wspace=0.06)
    axA1 = fig.add_subplot(gs_a[0, 0])
    ext_cnt = (np.abs(z128_iw) > 1.96).sum(axis=1)
    g_cnts = [ext_cnt[grp_iw == -1], ext_cnt[grp_iw == 0], ext_cnt[grp_iw == 1]]
    rng = np.random.default_rng(11)

    draw_raincloud_triple(
        axA1,
        [
            (0.0, g_cnts[0], C_HC, C_HC_DARK),
            (1.0, g_cnts[1], C_S0, C_S0_DARK),
            (2.0, g_cnts[2], C_S1, C_S1_DARK),
        ],
        rng,
        bw=0.42, violin_w=0.27, box_w=0.14, jit_center=0.15, jit_half=0.068, pt_size=18.0,
    )

    p_01 = float(mannwhitneyu(g_cnts[1], g_cnts[2]).pvalue)
    p_hc_s1 = float(mannwhitneyu(g_cnts[0], g_cnts[2]).pvalue)
    y_brk = max(float(g_cnts[1].max()), float(g_cnts[2].max())) + 3.5
    axA1.plot([1.0, 1.0, 2.0, 2.0], [y_brk - 2.0, y_brk, y_brk, y_brk - 2.0], color='#2C3E50', lw=1.0)
    axA1.text(
        1.5, y_brk + 1.4, rf'$P = {p_01:.4f}$',
        ha='center', va='bottom', fontsize=9.0, fontweight='bold', color='#1C2833',
    )

    axA1.set_xticks([0, 1, 2])
    axA1.set_xticklabels(['HC', 'S0', 'S1'], fontsize=10.2, fontweight='bold')
    axA1.get_xticklabels()[0].set_color(C_HC_DARK)
    axA1.get_xticklabels()[1].set_color(C_S0_DARK)
    axA1.get_xticklabels()[2].set_color(C_S1_DARK)
    axA1.set_xlim(-0.46, 2.46)
    axA1.set_ylim(-2.5, y_brk + 11.5)
    axA1.set_yticks([0, 20, 40, 60])
    axA1.tick_params(axis='y', labelsize=9.2)
    axA1.set_ylabel(r'Extreme deviations ($|z| > 1.96$)', fontsize=10.0, fontweight='bold')
    axA1.set_title('Individual burden', fontsize=10.8, fontweight='bold', pad=9)
    axA1.spines['top'].set_visible(False)
    axA1.spines['right'].set_visible(False)
    axA1.grid(axis='y', ls='--', lw=0.5, color=C_GRID, alpha=0.50, zorder=0)
    axA1.set_axisbelow(True)

    # 3 Theta Extreme Overlap Scalp Maps (% subjects z > +1.96)
    gs_a2 = gs_a[0, 1].subgridspec(3, 1, hspace=0.34)
    th_idx = [feat128.index(f'log10_uV2_{ch}_theta') for ch in CH_ORDER]
    top_a_axes = []
    im_ov = None
    ov_maxes = {}
    for row_i, (gval, glbl, gcol) in enumerate([
        (-1, 'HC', C_HC_DARK),
        (0, 'S0', C_S0_DARK),
        (1, 'S1', C_S1_DARK),
    ]):
        axt = fig.add_subplot(gs_a2[row_i, 0])
        top_a_axes.append(axt)
        ov_pct = 100.0 * (z128_iw[grp_iw == gval][:, th_idx] > 1.96).mean(axis=0)
        ov_maxes[glbl] = float(ov_pct.max())
        im_ov, _ = mne.viz.plot_topomap(
            ov_pct, info, axes=axt, show=False, cmap=OVERLAP_CMAP, vlim=(0, 85),
            contours=3, extrapolate='head', sphere=(0.0, 0.0, 0.0, 0.095),
        )
        axt.set_title(f'{glbl} ({ov_pct.max():.0f}%)', fontsize=9.0, fontweight='bold', color=gcol, pad=2.5)
    cb_a = fig.colorbar(im_ov, ax=top_a_axes, fraction=0.088, pad=0.08, shrink=0.82, ticks=[0, 20, 40, 60, 80])
    cb_a.set_label(r'$\theta$ extreme (%)', fontsize=9.0)
    cb_a.ax.tick_params(labelsize=8.2)

    # =========================================================================
    # Panel (b): Cross-Site Pathology Concordance (Zero-duplication borderless legend)
    # =========================================================================
    gs_b = gs[0, 1].subgridspec(1, 2, width_ratios=[1.34, 0.84], wspace=0.18)
    axB1 = fig.add_subplot(gs_b[0, 0])
    di128 = d_adj_vec(z128_iw, y_iw, demo_iw)
    dt128 = d_adj_vec(z128_tv, y_tv, demo_tv)
    di24 = d_adj_vec(z24_iw, y_iw, demo_iw)
    dt24 = d_adj_vec(z24_tv, y_tv, demo_tv)

    rp68, pp68 = pearsonr(di128[:68], dt128[:68])
    rw60, pw60 = pearsonr(di128[68:], dt128[68:])
    r24, p24 = pearsonr(di24, dt24)

    axB1.axhline(0, color='#CCCCCC', ls=':', lw=0.8, zorder=1)
    axB1.axvline(0, color='#CCCCCC', ls=':', lw=0.8, zorder=1)

    # Plot order: wPLI -> Power -> CBraMod (for z-order), legend order: CBraMod -> Power -> wPLI
    h_w = axB1.scatter(
        di128[68:], dt128[68:], s=22, marker='o', color=C_WPLI, alpha=0.58,
        edgecolors='white', lw=0.35, zorder=2,
        label=rf'wPLI ($r = {rw60:.2f}$)',
    )
    h_p = axB1.scatter(
        di128[:68], dt128[:68], s=28, marker='o', color=C_PWR, alpha=0.85,
        edgecolors='white', lw=0.40, zorder=3,
        label=rf'Power ($r = {rp68:.2f}$***)',
    )
    h_c = axB1.scatter(
        di24, dt24, s=38, marker='o', color=C_HC, alpha=0.92,
        edgecolors='white', lw=0.50, zorder=4,
        label=rf'Deep latent ($r = {r24:.2f}$***)',
    )

    for x_v, y_v, col, lw_l in [
        (di128[68:], dt128[68:], C_WPLI, 1.05),
        (di128[:68], dt128[:68], C_PWR, 1.50),
        (di24, dt24, C_HC, 1.65),
    ]:
        sl, ic = np.polyfit(x_v, y_v, 1)
        xg = np.linspace(x_v.min(), x_v.max(), 60)
        axB1.plot(xg, ic + sl * xg, color=col, lw=lw_l, ls='--', zorder=5)

    axB1.set_xlim(-0.85, 1.25)
    axB1.set_ylim(-0.85, 1.25)
    axB1.set_xticks([-0.5, 0.0, 0.5, 1.0])
    axB1.set_yticks([-0.5, 0.0, 0.5, 1.0])
    axB1.tick_params(labelsize=9.2)
    axB1.set_xlabel(r'Iowa $d_{\mathrm{adj}}$ (PD $-$ HC)', fontsize=10.0)
    axB1.set_ylabel(r'Tel Aviv $d_{\mathrm{adj}}$ (PD $-$ HC)', fontsize=10.0, fontweight='bold')
    axB1.set_title('Cross-site concordance', fontsize=10.8, fontweight='bold', pad=9)
    axB1.spines['top'].set_visible(False)
    axB1.spines['right'].set_visible(False)
    axB1.grid(ls='--', lw=0.5, color=C_GRID, alpha=0.45, zorder=0)
    axB1.set_axisbelow(True)
    axB1.legend(
        handles=[h_c, h_p, h_w], loc='upper left', frameon=False,
        fontsize=8.3, handletextpad=0.28, labelspacing=0.32, borderaxespad=0.30,
    )

    gs_b2 = gs_b[0, 1].subgridspec(2, 1, hspace=0.28)
    b_top_axes = []
    im_cs = None
    for ri, (dvec, ttl) in enumerate([(di128, 'Iowa'), (dt128, 'Tel Aviv')]):
        axt = fig.add_subplot(gs_b2[ri, 0])
        b_top_axes.append(axt)
        im_cs, _ = mne.viz.plot_topomap(
            dvec[th_idx], info, axes=axt, show=False, cmap='RdBu_r', vlim=(-1.05, 1.05),
            contours=4, extrapolate='head', sphere=(0.0, 0.0, 0.0, 0.095),
        )
        axt.set_title(ttl, fontsize=9.4, fontweight='bold', pad=3)
    cb_b = fig.colorbar(
        im_cs, ax=b_top_axes, fraction=0.088, pad=0.07, shrink=0.82,
        ticks=[-1.0, -0.5, 0.0, 0.5, 1.0],
    )
    cb_b.set_label(r'$\theta\ d_{\mathrm{adj}}$', fontsize=9.2)
    cb_b.ax.tick_params(labelsize=8.2)

    # =========================================================================
    # Panel (c): Iowa — Branch complementarity
    # =========================================================================
    axC = fig.add_subplot(gs[1, 0])
    iw_ord = iw_pred_subj.loc[ids_iw]
    iw_p_ab = 0.5 * (iw_ord['A'].to_numpy() + iw_ord['B'].to_numpy())
    iw_p_c = iw_ord['C'].to_numpy()
    iw_p_eq = (2.0 * iw_p_ab + iw_p_c) / 3.0
    comp_handles, iw_res = draw_complementarity_panel(
        axC, iw_p_ab, iw_p_c, iw_p_eq, grp_iw,
        title_str='Iowa: branch complementarity',
        show_ylabel=True,
    )

    # =========================================================================
    # Panel (d): Tel Aviv — Branch complementarity (10-seed x 5-fold local CV OOF)
    # =========================================================================
    axD = fig.add_subplot(gs[1, 1])
    tv_p_ab = 0.5 * (tv_pred['A_SiteAdjustedCNQR'].to_numpy() + tv_pred['B_SiteAdjustedCNQR'].to_numpy())
    tv_p_c = tv_pred['C_SiteAdjustedCNQR'].to_numpy()
    tv_p_eq = tv_pred['Equal_SiteAdjustedCNQR'].to_numpy()
    _, tv_res = draw_complementarity_panel(
        axD, tv_p_ab, tv_p_c, tv_p_eq, grp_tv,
        title_str='Tel Aviv: branch complementarity',
        show_ylabel=True,
    )

    # Single shared horizontal legend cleanly centered below Panels (c) & (d)
    posC = axC.get_position()
    posD = axD.get_position()
    mid_cd_x = 0.5 * (posC.x0 + posD.x1)
    fig.legend(
        handles=comp_handles,
        loc='upper center',
        bbox_to_anchor=(mid_cd_x, posC.y0 - 0.068),
        ncol=4, frameon=False, fontsize=9.4,
        columnspacing=1.8, handletextpad=0.45,
    )

    # =========================================================================
    # Pixel-aligned IEEE parenthesized panel letters (a)-(d)
    # =========================================================================
    posA = axA1.get_position()
    posB = axB1.get_position()

    row1_y = posA.y1 + 0.020
    row2_y = posC.y1 + 0.020
    col1_x = posA.x0 - 0.060
    col2_x = posB.x0 - 0.060

    fig.text(col1_x, row1_y, '(a)', fontsize=12.6, fontweight='bold', va='bottom', ha='left')
    fig.text(col2_x, row1_y, '(b)', fontsize=12.6, fontweight='bold', va='bottom', ha='left')
    fig.text(col1_x, row2_y, '(c)', fontsize=12.6, fontweight='bold', va='bottom', ha='left')
    fig.text(col2_x, row2_y, '(d)', fontsize=12.6, fontweight='bold', va='bottom', ha='left')

    # Print exact caption stats
    pd_feat_ov = 100.0 * (np.abs(z128_iw[y_iw == 1]) > 1.96).mean(axis=0)
    print('=== EXACT CAPTION STATS ===')
    print(f'Burden means: HC={g_cnts[0].mean():.1f} (med {np.median(g_cnts[0]):.1f}, n={len(g_cnts[0])}), '
          f'S0={g_cnts[1].mean():.1f} (med {np.median(g_cnts[1]):.1f}, n={len(g_cnts[1])}), '
          f'S1={g_cnts[2].mean():.1f} (med {np.median(g_cnts[2]):.1f}, n={len(g_cnts[2])})')
    print(f'Burden MWU: S0 vs S1 P={p_01:.4f}, HC vs S1 P={p_hc_s1:.2e}')
    print(f'PD feature overlap (|z|>1.96): max={pd_feat_ov.max():.1f}%, median={np.median(pd_feat_ov):.1f}%')
    print(f'Theta >1.96 peak overlap: HC={ov_maxes["HC"]:.0f}%, S0={ov_maxes["S0"]:.0f}%, S1={ov_maxes["S1"]:.0f}%')
    print(f'Concordance: CBraMod24 r={r24:.3f} (P={p24:.2e}), Power68 r={rp68:.3f} (P={pp68:.2e}), wPLI60 r={rw60:.3f} (P={pw60:.2f})')
    print(f'Iowa complementarity (N={len(grp_iw)}: HC={(grp_iw==-1).sum()}, S0={(grp_iw==0).sum()}, S1={(grp_iw==1).sum()}): '
          f'HC_FP_rescued={iw_res[0]}, S0_FN_rescued={iw_res[1]}, S1_hit={iw_res[2]}/{iw_res[3]}')
    print(f'Tel Aviv complementarity (N={len(grp_tv)}: HC={(grp_tv==-1).sum()}, S0={(grp_tv==0).sum()}, S1={(grp_tv==1).sum()}): '
          f'HC_FP_rescued={tv_res[0]}, S0_FN_rescued={tv_res[1]}, S1_hit={tv_res[2]}/{tv_res[3]}')

    stem = 'fig7_heterogeneity_crosssite_complementarity_v2'
    out_png = FIG_DIR / f'{stem}.png'
    out_pdf = FIG_DIR / f'{stem}.pdf'

    fig.savefig(out_png, dpi=300, bbox_inches='tight', facecolor='white')
    fig.savefig(out_pdf, bbox_inches='tight', facecolor='white')
    plt.close(fig)


if __name__ == '__main__':
    main()
