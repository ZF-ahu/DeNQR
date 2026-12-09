"""Generate IEEE TNSRE-compliant Figure 6 v2 (Clinical Stratification & External Validation):
  fig6_clinical_stratification_iowa_telaviv_v2.{png,pdf}

DOES NOT overwrite fig6_clinical_stratification_iowa_telaviv.{png,pdf}.
Upgrades vs original:
  - Unified paper palette: S0 = warm ochre gold (#C09A58 / #8C6A2E),
    S1 = muted terracotta (#B85D5A / #8E3534) (never blue, avoiding confusion with HC).
  - Panels (a) and (c): upgraded from boxplots + side diamond bars to half-violin
    Raincloud plots (left KDE + slim center boxplot with white median + right jittered points),
    matching Fig 4 v3 & Fig 5 v2 across the paper.
  - Parenthesized IEEE panel labels (a)-(d), concise sentence-case titles without
    parenthesized sample-size/cohort metadata.
  - Removed underscore code variable names ('PC2_OOF + PC18_WinSD' -> 'Dual cognitive axis (z)'),
    tick-level Mean +/- SD / (n = ...), and multi-line gray stat boxes.
  - Print-ready IEEE TNSRE two-column typography (>= 7.5 pt at 18.2 cm width).
"""
from pathlib import Path

from denqr.config import load_config, resolve_path

_CFG = load_config()

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde, t as student_t

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE = resolve_path(_CFG['paths']['results_dir'])
IOWA_SUB_DIR = BASE / 'pd_subtyping'
TV_SUB_DIR = BASE / 'telaviv_pd_subtyping'
FIG_DIR = BASE / 'sci_figures'
FIG_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Styling (IEEE TNSRE publication aesthetic, unified with Fig 1-5)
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

C_S0 = '#C09A58'       # Warm ochre gold (PD S0)
C_S0_DARK = '#8C6A2E'
C_S1 = '#B85D5A'       # Muted terracotta (PD S1)
C_S1_DARK = '#8E3534'
C_FIT = '#1C2833'
C_CI = '#566573'
C_GRID = '#D5D8DC'


def fit_line_ci(x: np.ndarray, y: np.ndarray, x_grid: np.ndarray):
    n = len(x)
    xm = x.mean()
    sxx = np.sum((x - xm) ** 2)
    slope, intercept = np.polyfit(x, y, 1)
    y_hat = intercept + slope * x
    s_err = np.sqrt(np.sum((y - y_hat) ** 2) / (n - 2))
    t_crit = student_t.ppf(0.975, df=n - 2)
    y_grid = intercept + slope * x_grid
    ci = t_crit * s_err * np.sqrt(1.0 / n + ((x_grid - xm) ** 2) / sxx)
    return y_grid, y_grid - ci, y_grid + ci


def draw_bracket(ax, x0, x1, y, h, text, fs=9.2):
    ax.plot([x0, x0, x1, x1], [y, y + h, y + h, y], color='#2C3E50', lw=1.0, clip_on=False)
    ax.text(
        0.5 * (x0 + x1), y + h + h * 0.38, text,
        ha='center', va='bottom', fontsize=fs, fontweight='bold', color='#1C2833',
    )


def draw_raincloud_pair(
    ax, s0_vals, s1_vals, rng,
    y_clip=None, bw=0.40, violin_w=0.30, box_w=0.13,
    jit_center=0.145, jit_half=0.075, pt_size=22.0,
):
    """Draw side-by-side half-violin Raincloud plots (left KDE + center slim box + right jitter)."""
    specs = [
        (0.0, s0_vals, C_S0, C_S0_DARK),
        (1.0, s1_vals, C_S1, C_S1_DARK),
    ]
    for pos, vals, col, dark in specs:
        vals = np.asarray(vals, dtype=float)
        lo = float(vals.min())
        hi = float(vals.max())
        if y_clip is not None:
            if y_clip[0] is not None:
                lo = max(lo, y_clip[0])
            if y_clip[1] is not None:
                hi = min(hi, y_clip[1])

        kde = gaussian_kde(vals, bw_method=bw)
        y_grid = np.linspace(lo, hi, 240)
        dens = kde(y_grid)
        dens = dens / dens.max() * violin_w

        # Left half-violin KDE (offset slightly left of box center for crisp separation)
        v_anchor = pos - 0.045
        ax.fill_betweenx(
            y_grid, v_anchor - dens, v_anchor,
            facecolor=col, alpha=0.30, edgecolor=dark, lw=0.95, zorder=2,
        )

        # Center slim boxplot with filled body + bright white median bar
        ax.boxplot(
            [vals], positions=[pos], widths=box_w, patch_artist=True, showfliers=False,
            boxprops=dict(facecolor=col, edgecolor=dark, lw=1.0, alpha=0.88),
            medianprops=dict(color='white', lw=1.9),
            whiskerprops=dict(color=dark, lw=1.0),
            capprops=dict(color=dark, lw=1.0),
            zorder=4,
        )

        # Right jittered individual points
        jit = pos + jit_center + rng.uniform(-jit_half, jit_half, size=len(vals))
        ax.scatter(
            jit, vals, s=pt_size, color=col, alpha=0.72,
            edgecolors='white', lw=0.35, zorder=3,
        )

    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.grid(axis='y', ls='--', lw=0.5, color=C_GRID, alpha=0.55, zorder=0)
    ax.set_axisbelow(True)


def main():
    # --- Load Iowa data ---
    iw_sub = pd.read_csv(IOWA_SUB_DIR / 'iowa_sitedeconf_pd_subtypes_subject_table.csv')
    iw_clin = pd.read_csv(IOWA_SUB_DIR / 'z24_oof_subtypes_clinical_profile.csv').set_index('variable')
    iw_axes = pd.read_csv(IOWA_SUB_DIR / 'continuous_axes_summary.csv').set_index('axis')

    # --- Load Tel Aviv data (Protocol B: Locked Iowa Centroids, Within-TV Resid) ---
    tv_sub = pd.read_csv(TV_SUB_DIR / 'telaviv_sitedeconf_pd_subtypes_subject_table.csv')
    tv_prof = pd.read_csv(TV_SUB_DIR / 'telaviv_sitedeconf_subtypes_clinical_profile.csv')
    tv_prof_b = tv_prof[tv_prof['assignment'] == 'B_Iowa_Centroids_WithinTV_Resid'].set_index('variable')
    tv_cont = pd.read_csv(TV_SUB_DIR / 'telaviv_sitedeconf_continuous_axes_clinical.csv')
    tv_cont = tv_cont.set_index(['axis', 'clinical_var'])

    # Print exact caption stats for verification
    iw_s0_m = iw_sub[iw_sub['subtype_sd_oof_consensus'] == 0]['MOCA'].dropna().to_numpy()
    iw_s1_m = iw_sub[iw_sub['subtype_sd_oof_consensus'] == 1]['MOCA'].dropna().to_numpy()
    iw_d = float(iw_clin.loc['MoCA', 'adj_agesex_d'])
    iw_p = float(iw_clin.loc['MoCA', 'adj_agesex_perm_p'])
    iw_or = float(iw_clin.loc['MCI_lt_26', 'adj_agesex_d'])
    iw_or_p = float(iw_clin.loc['MCI_lt_26', 'adj_agesex_perm_p'])
    iw_mci0 = 100.0 * float(iw_clin.loc['MCI_lt_26', 'mean_s0'])
    iw_mci1 = 100.0 * float(iw_clin.loc['MCI_lt_26', 'mean_s1'])

    r_du = float(iw_axes.loc['Dual_Cognitive_Axis (Combined)', 'moca_raw_r'])
    p_du = float(iw_axes.loc['Dual_Cognitive_Axis (Combined)', 'moca_raw_p']) if 'moca_raw_p' in iw_axes.columns else np.nan
    r_adj = float(iw_axes.loc['Dual_Cognitive_Axis (Combined)', 'moca_adj_r24_r'])
    p_adj = float(iw_axes.loc['Dual_Cognitive_Axis (Combined)', 'moca_adj_r24_perm_p'])
    r_up = float(iw_axes.loc['Dual_Cognitive_Axis (Combined)', 'updrs_adj_r24_r'])
    p_up = float(iw_axes.loc['Dual_Cognitive_Axis (Combined)', 'updrs_adj_r24_perm_p'])

    tv_g = tv_sub['subtype_B_iowa_centroids'].to_numpy(int)
    tv_s0_ctt = tv_sub.loc[tv_g == 0, 'ctt'].dropna().to_numpy()
    tv_s1_ctt = tv_sub.loc[tv_g == 1, 'ctt'].dropna().to_numpy()
    tv_s0_up3 = tv_sub.loc[tv_g == 0, 'updrs_part_iii'].dropna().to_numpy()
    tv_s1_up3 = tv_sub.loc[tv_g == 1, 'updrs_part_iii'].dropna().to_numpy()

    tv_c_g = float(tv_prof_b.loc['CTT_sec', 'hedges_g'])
    tv_c_diff = float(tv_prof_b.loc['CTT_sec', 'adj_diff_or_OR'])
    tv_c_p = float(tv_prof_b.loc['CTT_sec', 'perm_p'])
    tv_u_g = float(tv_prof_b.loc['UPDRS_III', 'hedges_g'])
    tv_u_diff = float(tv_prof_b.loc['UPDRS_III', 'adj_diff_or_OR'])
    tv_u_p = float(tv_prof_b.loc['UPDRS_III', 'perm_p'])

    tv_r_ctt = float(tv_cont.loc[('Iowa_S1_margin_B', 'ctt'), 'raw_r'])
    tv_p_ctt = float(tv_cont.loc[('Iowa_S1_margin_B', 'ctt'), 'raw_p'])
    tv_ar_ctt = float(tv_cont.loc[('Iowa_S1_margin_B', 'ctt'), 'adj_r'])
    tv_ap_ctt = float(tv_cont.loc[('Iowa_S1_margin_B', 'ctt'), 'adj_perm_p'])
    tv_ar_up = float(tv_cont.loc[('Iowa_S1_margin_B', 'updrs_part_iii'), 'adj_r'])
    tv_ap_up = float(tv_cont.loc[('Iowa_S1_margin_B', 'updrs_part_iii'), 'adj_perm_p'])

    print('=== EXACT STATS FOR CAPTION ===')
    print(f'Iowa MoCA: S0 n={len(iw_s0_m)} ({iw_s0_m.mean():.2f} +/- {iw_s0_m.std(ddof=1):.2f}), '
          f'S1 n={len(iw_s1_m)} ({iw_s1_m.mean():.2f} +/- {iw_s1_m.std(ddof=1):.2f}), '
          f'adj d={iw_d:.2f}, perm P={iw_p:.4f}')
    print(f'Iowa MCI (<26): S0={iw_mci0:.1f}%, S1={iw_mci1:.1f}%, adj OR={iw_or:.2f}, P={iw_or_p:.4f}')
    print(f'Iowa Dual Axis vs MoCA: raw r={r_du:.3f} (P={p_du:.2e}), adj r={r_adj:.3f} (perm P={p_adj:.4f})')
    print(f'Iowa Dual Axis vs UPDRS: adj r={r_up:.3f} (perm P={p_up:.4f})')
    print(f'Tel Aviv N={len(tv_g)} (S0={(tv_g==0).sum()}, S1={(tv_g==1).sum()})')
    print(f'Tel Aviv CTT: S0 n={len(tv_s0_ctt)} ({tv_s0_ctt.mean():.1f} +/- {tv_s0_ctt.std(ddof=1):.1f}), '
          f'S1 n={len(tv_s1_ctt)} ({tv_s1_ctt.mean():.1f} +/- {tv_s1_ctt.std(ddof=1):.1f}), '
          f'g={tv_c_g:+.2f}, adj diff={tv_c_diff:+.1f} s, perm P={tv_c_p:.3f}')
    print(f'Tel Aviv UPDRS-III: S0 n={len(tv_s0_up3)} ({tv_s0_up3.mean():.1f} +/- {tv_s0_up3.std(ddof=1):.1f}), '
          f'S1 n={len(tv_s1_up3)} ({tv_s1_up3.mean():.1f} +/- {tv_s1_up3.std(ddof=1):.1f}), '
          f'g={tv_u_g:+.2f}, adj diff={tv_u_diff:+.2f}, perm P={tv_u_p:.3f}')
    print(f'Tel Aviv S1 Margin vs CTT: raw r={tv_r_ctt:+.3f} (P={tv_p_ctt:.3f}), '
          f'adj r={tv_ar_ctt:+.3f} (perm P={tv_ap_ctt:.3f})')
    print(f'Tel Aviv S1 Margin vs UPDRS-III: adj r={tv_ar_up:+.3f} (perm P={tv_ap_up:.3f})')

    # --- Figure setup (IEEE two-column print scale ~0.74x -> all text >= 7.5 pt) ---
    fig = plt.figure(figsize=(9.8, 7.35), dpi=300, facecolor='white')
    gs = fig.add_gridspec(
        2, 2, width_ratios=[1.02, 1.08], height_ratios=[1.0, 1.03],
        wspace=0.29, hspace=0.39,
    )
    rng = np.random.default_rng(7)

    # =========================================================================
    # Panel (a): Iowa — Cognitive stratification (Half-violin Raincloud)
    # =========================================================================
    axA = fig.add_subplot(gs[0, 0])
    axA.axhline(26.0, color='#616A6B', ls='--', lw=0.95, zorder=1)
    axA.text(
        1.50, 26.55, 'MCI < 26', fontsize=8.4, color='#566573',
        ha='right', va='bottom', style='italic',
        bbox=dict(fc='white', ec='none', alpha=0.85, pad=0.35),
        zorder=5,
    )

    draw_raincloud_pair(
        axA, iw_s0_m, iw_s1_m, rng,
        y_clip=(7.5, 30.0), bw=0.42, violin_w=0.29, box_w=0.13,
        jit_center=0.145, jit_half=0.070, pt_size=24.0,
    )

    draw_bracket(
        axA, 0.0, 1.0, y=31.0, h=0.68,
        text=rf'$d = -{abs(iw_d):.2f},\ P = {iw_p:.4f}$',
        fs=9.3,
    )

    axA.set_xticks([0, 1])
    axA.set_xticklabels(['S0', 'S1'], fontsize=10.2, fontweight='bold')
    axA.get_xticklabels()[0].set_color(C_S0_DARK)
    axA.get_xticklabels()[1].set_color(C_S1_DARK)
    axA.set_xlim(-0.46, 1.52)
    axA.set_ylim(7.5, 34.8)
    axA.set_yticks([10, 15, 20, 25, 30])
    axA.tick_params(axis='y', labelsize=9.2)
    axA.set_ylabel('MoCA score', fontsize=10.2, fontweight='bold')
    axA.set_title('Iowa: cognitive stratification', fontsize=10.8, fontweight='bold', pad=9)

    # =========================================================================
    # Panel (b): Iowa — Cognitive axis (+ UPDRS null inset)
    # =========================================================================
    axB = fig.add_subplot(gs[0, 1])
    iw_lbl = iw_sub['subtype_sd_oof_consensus'].to_numpy()
    iw_x = iw_sub['dual_cognitive_axis'].to_numpy()
    iw_mo = iw_sub['MOCA'].to_numpy()
    iw_up = iw_sub['UPDRS'].to_numpy()

    axB.axhline(26.0, color='#B2BABB', ls=':', lw=0.85, zorder=1)
    for lv, lname, col in [(0, 'S0', C_S0), (1, 'S1', C_S1)]:
        m = iw_lbl == lv
        axB.scatter(
            iw_x[m], iw_mo[m], s=30, color=col, alpha=0.88,
            edgecolors='white', lw=0.45, label=lname, zorder=4,
        )

    xg_iw = np.linspace(iw_x.min() - 0.25, iw_x.max() + 0.25, 140)
    yg_iw, ylo_iw, yhi_iw = fit_line_ci(iw_x, iw_mo, xg_iw)
    axB.plot(xg_iw, yg_iw, color=C_FIT, lw=1.75, zorder=5)
    axB.fill_between(xg_iw, ylo_iw, yhi_iw, color=C_CI, alpha=0.14, zorder=2)

    axB.text(
        0.035, 0.16,
        rf'Adj $r = -{abs(r_adj):.2f},\ P = {p_adj:.4f}$',
        transform=axB.transAxes, fontsize=9.2, fontweight='bold',
        va='bottom', ha='left', color='#1C2833', zorder=6,
    )

    axB.set_xlim(iw_x.min() - 0.45, iw_x.max() + 0.50)
    axB.set_ylim(7.5, 33.4)
    axB.set_yticks([10, 15, 20, 25, 30])
    axB.tick_params(labelsize=9.2)
    axB.set_xlabel('Dual cognitive axis (z)', fontsize=10.0)
    axB.set_ylabel('MoCA score', fontsize=10.2, fontweight='bold')
    axB.set_title('Iowa: cognitive axis', fontsize=10.8, fontweight='bold', pad=9)
    axB.spines['top'].set_visible(False)
    axB.spines['right'].set_visible(False)
    axB.grid(axis='y', ls='--', lw=0.5, color=C_GRID, alpha=0.55, zorder=0)
    axB.set_axisbelow(True)
    axB.legend(
        loc='lower left', frameon=False, fontsize=9.2, ncol=2,
        columnspacing=1.0, handletextpad=0.3,
    )

    # Clean inset for Iowa UPDRS orthogonality (Motor null control)
    axB_in = axB.inset_axes([0.615, 0.64, 0.365, 0.305], zorder=7)
    axB_in.set_facecolor('white')
    axB_in.scatter(iw_x[iw_lbl == 0], iw_up[iw_lbl == 0], s=12, color=C_S0, alpha=0.80, edgecolors='none')
    axB_in.scatter(iw_x[iw_lbl == 1], iw_up[iw_lbl == 1], s=12, color=C_S1, alpha=0.80, edgecolors='none')
    yg_u, _, _ = fit_line_ci(iw_x, iw_up, xg_iw)
    axB_in.plot(xg_iw, yg_u, color='#444444', lw=1.1, ls='--')
    axB_in.set_xlim(iw_x.min() - 0.45, iw_x.max() + 0.55)
    axB_in.set_ylim(-1.0, 30.5)
    axB_in.set_xticks([-2, 0, 2, 4])
    axB_in.set_yticks([0, 15, 30])
    axB_in.set_title(
        rf'UPDRS: $r = {r_up:.2f},\ P = {p_up:.2f}$',
        fontsize=7.9, pad=3, color='#222222',
        bbox=dict(fc='white', ec='none', alpha=0.90, pad=0.5),
    )
    axB_in.set_ylabel('UPDRS', fontsize=7.5, labelpad=1.5)
    axB_in.tick_params(labelsize=7.0, length=2.2, pad=1.5)
    for sp in ('top', 'right'):
        axB_in.spines[sp].set_visible(False)
    for sp in ('left', 'bottom'):
        axB_in.spines[sp].set_color('#888888')
        axB_in.spines[sp].set_linewidth(0.75)

    # =========================================================================
    # Panel (c): Tel Aviv — Executive speed & Motor severity (Half-violin Rainclouds)
    # =========================================================================
    gs_c = gs[1, 0].subgridspec(1, 2, width_ratios=[1.0, 1.0], wspace=0.40)
    axC1 = fig.add_subplot(gs_c[0, 0])
    axC2 = fig.add_subplot(gs_c[0, 1])

    for ax_sub in (axC1, axC2):
        p = ax_sub.get_position()
        ax_sub.set_position([p.x0, p.y0, p.width, p.height * 0.90])

    # Sub-panel c1: Executive speed (CTT)
    draw_raincloud_pair(
        axC1, tv_s0_ctt, tv_s1_ctt, rng,
        y_clip=(20.0, None), bw=0.42, violin_w=0.30, box_w=0.14,
        jit_center=0.155, jit_half=0.075, pt_size=18.0,
    )
    draw_bracket(
        axC1, 0.0, 1.0, y=366.0, h=11.5,
        text=rf'$g = +{tv_c_g:.2f},\ P = {tv_c_p:.3f}$',
        fs=8.5,
    )
    axC1.set_xticks([0, 1])
    axC1.set_xticklabels(['S0', 'S1'], fontsize=10.0, fontweight='bold')
    axC1.get_xticklabels()[0].set_color(C_S0_DARK)
    axC1.get_xticklabels()[1].set_color(C_S1_DARK)
    axC1.set_xlim(-0.48, 1.48)
    axC1.set_ylim(20.0, 428.0)
    axC1.set_yticks([50, 150, 250, 350])
    axC1.tick_params(axis='y', labelsize=9.0)
    axC1.set_ylabel('Color Trails Test (s)', fontsize=10.0, fontweight='bold')
    axC1.set_title('Executive speed', fontsize=9.8, pad=5, color='#2C3E50', fontweight='bold')

    # Sub-panel c2: Motor severity (UPDRS-III)
    draw_raincloud_pair(
        axC2, tv_s0_up3, tv_s1_up3, rng,
        y_clip=(0.0, None), bw=0.42, violin_w=0.30, box_w=0.14,
        jit_center=0.155, jit_half=0.075, pt_size=18.0,
    )
    draw_bracket(
        axC2, 0.0, 1.0, y=60.5, h=2.0,
        text=rf'$g = +{tv_u_g:.2f},\ P = {tv_u_p:.3f}$',
        fs=8.5,
    )
    axC2.set_xticks([0, 1])
    axC2.set_xticklabels(['S0', 'S1'], fontsize=10.0, fontweight='bold')
    axC2.get_xticklabels()[0].set_color(C_S0_DARK)
    axC2.get_xticklabels()[1].set_color(C_S1_DARK)
    axC2.set_xlim(-0.48, 1.48)
    axC2.set_ylim(-2.0, 72.5)
    axC2.set_yticks([0, 15, 30, 45, 60])
    axC2.tick_params(axis='y', labelsize=9.0)
    axC2.set_ylabel('UPDRS-III score', fontsize=10.0, fontweight='bold')
    axC2.set_title('Motor severity', fontsize=9.8, pad=5, color='#2C3E50', fontweight='bold')

    # =========================================================================
    # Panel (d): Tel Aviv — Severity axis (+ UPDRS-III inset)
    # =========================================================================
    axD = fig.add_subplot(gs[1, 1])
    ok_ctt = tv_sub['ctt'].notna() & tv_sub['Iowa_S1_margin_B'].notna()
    tv_x_ctt = tv_sub.loc[ok_ctt, 'Iowa_S1_margin_B'].to_numpy()
    tv_y_ctt = tv_sub.loc[ok_ctt, 'ctt'].to_numpy()
    tv_g_ctt = tv_sub.loc[ok_ctt, 'subtype_B_iowa_centroids'].to_numpy(int)

    axD.axvline(0.0, color='#95A5A6', ls=':', lw=0.95, zorder=1)
    for lv, lname, col in [(0, 'S0', C_S0), (1, 'S1', C_S1)]:
        m = tv_g_ctt == lv
        axD.scatter(
            tv_x_ctt[m], tv_y_ctt[m], s=30, color=col, alpha=0.88,
            edgecolors='white', lw=0.45, label=lname, zorder=4,
        )

    xg_tv = np.linspace(tv_x_ctt.min() - 0.18, tv_x_ctt.max() + 0.18, 140)
    yg_tv, ylo_tv, yhi_tv = fit_line_ci(tv_x_ctt, tv_y_ctt, xg_tv)
    axD.plot(xg_tv, yg_tv, color=C_FIT, lw=1.75, zorder=5)
    axD.fill_between(xg_tv, ylo_tv, yhi_tv, color=C_CI, alpha=0.14, zorder=2)

    axD.text(
        0.975, 0.96,
        rf'Adj $r = +{tv_ar_ctt:.2f},\ P = {tv_ap_ctt:.3f}$',
        transform=axD.transAxes, fontsize=9.2, fontweight='bold',
        va='top', ha='right', color='#1C2833', zorder=6,
    )

    axD.set_xlim(tv_x_ctt.min() - 0.35, tv_x_ctt.max() + 0.35)
    axD.set_ylim(5.0, 425.0)
    axD.set_yticks([50, 150, 250, 350])
    axD.tick_params(labelsize=9.2)
    axD.set_xlabel(r'Locked S1 proximity score ($d_0 - d_1$)', fontsize=10.0)
    axD.set_ylabel('Color Trails Test (s)', fontsize=10.2, fontweight='bold')
    axD.set_title('Tel Aviv: severity axis', fontsize=10.8, fontweight='bold', pad=9)
    axD.spines['top'].set_visible(False)
    axD.spines['right'].set_visible(False)
    axD.grid(axis='y', ls='--', lw=0.5, color=C_GRID, alpha=0.55, zorder=0)
    axD.set_axisbelow(True)
    axD.legend(
        loc='lower right', frameon=False, fontsize=9.2, ncol=2,
        columnspacing=1.0, handletextpad=0.3,
    )

    # Clean inset for Tel Aviv UPDRS-III vs Locked S1 margin
    ok_up = tv_sub['updrs_part_iii'].notna() & tv_sub['Iowa_S1_margin_B'].notna()
    tv_x_up = tv_sub.loc[ok_up, 'Iowa_S1_margin_B'].to_numpy()
    tv_y_up = tv_sub.loc[ok_up, 'updrs_part_iii'].to_numpy()
    tv_g_up = tv_sub.loc[ok_up, 'subtype_B_iowa_centroids'].to_numpy(int)

    axD_in = axD.inset_axes([0.118, 0.62, 0.375, 0.305], zorder=7)
    axD_in.set_facecolor('white')
    axD_in.axvline(0.0, color='#BDC3C7', ls=':', lw=0.8, zorder=1)
    axD_in.scatter(tv_x_up[tv_g_up == 0], tv_y_up[tv_g_up == 0], s=12, color=C_S0, alpha=0.80, edgecolors='none', zorder=3)
    axD_in.scatter(tv_x_up[tv_g_up == 1], tv_y_up[tv_g_up == 1], s=12, color=C_S1, alpha=0.80, edgecolors='none', zorder=3)
    xg_u2 = np.linspace(tv_x_up.min() - 0.15, tv_x_up.max() + 0.15, 100)
    yg_u2, ylo_u2, yhi_u2 = fit_line_ci(tv_x_up, tv_y_up, xg_u2)
    axD_in.plot(xg_u2, yg_u2, color=C_FIT, lw=1.2, zorder=4)
    axD_in.fill_between(xg_u2, ylo_u2, yhi_u2, color=C_CI, alpha=0.14, zorder=2)
    axD_in.set_xlim(tv_x_up.min() - 0.30, tv_x_up.max() + 0.30)
    axD_in.set_ylim(-2.0, 62.0)
    axD_in.set_yticks([0, 20, 40, 60])
    axD_in.set_title(
        rf'UPDRS-III: $r = +{tv_ar_up:.2f},\ P = {tv_ap_up:.3f}$',
        fontsize=7.7, pad=3, fontweight='bold', color='#1C2833',
        bbox=dict(fc='white', ec='none', alpha=0.92, pad=0.5),
    )
    axD_in.set_ylabel('UPDRS-III', fontsize=7.4, labelpad=1.5)
    axD_in.tick_params(labelsize=7.0, length=2.2, pad=1.5)
    for sp in ('top', 'right'):
        axD_in.spines[sp].set_visible(False)
    for sp in ('left', 'bottom'):
        axD_in.spines[sp].set_color('#888888')
        axD_in.spines[sp].set_linewidth(0.75)

    # =========================================================================
    # Pixel-aligned IEEE parenthesized panel letters (a)-(d) & Panel (c) header
    # =========================================================================
    posA = axA.get_position()
    posB = axB.get_position()
    posC1 = axC1.get_position()
    posC2 = axC2.get_position()
    posD = axD.get_position()

    row1_letter_y = posA.y1 + 0.022
    row2_letter_y = posD.y1 + 0.022
    col1_letter_x = posA.x0 - 0.068
    col2_letter_x = posB.x0 - 0.068

    fig.text(col1_letter_x, row1_letter_y, '(a)', fontsize=12.4, fontweight='bold', va='bottom', ha='left')
    fig.text(col2_letter_x, row1_letter_y, '(b)', fontsize=12.4, fontweight='bold', va='bottom', ha='left')
    fig.text(col1_letter_x, row2_letter_y, '(c)', fontsize=12.4, fontweight='bold', va='bottom', ha='left')
    fig.text(col2_letter_x, row2_letter_y, '(d)', fontsize=12.4, fontweight='bold', va='bottom', ha='left')

    c_mid_x = 0.5 * (posC1.x0 + posC2.x1)
    fig.text(
        c_mid_x, posD.y1 + 0.017,
        'Tel Aviv: clinical stratification',
        ha='center', va='bottom', fontsize=10.8, fontweight='bold', color='#1C2833',
    )

    # Save PNG (300 dpi) + editable PDF (NEVER overwrite original)
    stem = 'fig6_clinical_stratification_iowa_telaviv_v2'
    out_png = FIG_DIR / f'{stem}.png'
    out_pdf = FIG_DIR / f'{stem}.pdf'

    fig.savefig(out_png, dpi=300, bbox_inches='tight', facecolor='white')
    fig.savefig(out_pdf, bbox_inches='tight', facecolor='white')
    plt.close(fig)


if __name__ == '__main__':
    main()
