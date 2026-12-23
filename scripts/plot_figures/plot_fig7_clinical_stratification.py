"""Generate Fig. 7: PD clinical stratification and continuous severity axes across Iowa and Tel Aviv.

Outputs:
  fig7_clinical_stratification.{png,pdf}
"""
from __future__ import annotations

from denqr.config import load_config, resolve_path

_CFG = load_config()

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde, t as student_t

BASE = resolve_path(_CFG['paths']['results_dir'])
IOWA_SUB_DIR = BASE / 'pd_subtyping'
TV_SUB_DIR = BASE / 'telaviv_pd_subtyping'
FIG_DIR = resolve_path(_CFG['paths']['figures_output_dir'])
FIG_DIR.mkdir(parents=True, exist_ok=True)

C_S0 = '#C09A58'       # Warm ochre gold (PD S0)
C_S0_DARK = '#8C6A2E'
C_S1 = '#B85D5A'       # Muted terracotta (PD S1)
C_S1_DARK = '#8E3534'
C_DARK = '#1C2833'
C_GRID = '#D5D8DC'


def set_ieee_rc():
    plt.rcParams.update({
        'font.family': 'sans-serif',
        'font.sans-serif': ['Arial', 'DejaVu Sans'],
        'font.size': 11.5,
        'axes.labelsize': 12.0,
        'axes.titlesize': 12.6,
        'xtick.labelsize': 11.2,
        'ytick.labelsize': 11.2,
        'legend.fontsize': 10.8,
        'axes.edgecolor': '#2C3E50',
        'axes.linewidth': 1.0,
        'xtick.major.width': 0.95,
        'ytick.major.width': 0.95,
        'xtick.major.size': 4.0,
        'ytick.major.size': 4.0,
        'xtick.color': '#222222',
        'ytick.color': '#222222',
        'axes.labelcolor': '#1C2833',
        'text.color': '#1C2833',
        'pdf.fonttype': 42,
        'ps.fonttype': 42,
        'mathtext.default': 'regular',
    })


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


def draw_bracket(ax, x0, x1, y, h, text, fs=11.2):
    ax.plot([x0, x0, x1, x1], [y, y + h, y + h, y], color='#2C3E50', lw=1.05, clip_on=False)
    ax.text(0.5 * (x0 + x1), y + h + h * 0.32, text, ha='center', va='bottom', fontsize=fs, fontweight='bold', color=C_DARK)


def draw_raincloud_pair(ax, s0_vals, s1_vals, rng, y_clip=None, bw=0.40, violin_w=0.29, box_w=0.13, jit_center=0.145, jit_half=0.070, pt_size=24.0):
    for pos, vals, col, dark in [(0.0, s0_vals, C_S0, C_S0_DARK), (1.0, s1_vals, C_S1, C_S1_DARK)]:
        vals = np.asarray(vals, dtype=float)
        lo, hi = float(vals.min()), float(vals.max())
        if y_clip is not None:
            if y_clip[0] is not None:
                lo = max(lo, y_clip[0])
            if y_clip[1] is not None:
                hi = min(hi, y_clip[1])
        kde = gaussian_kde(vals, bw_method=bw)
        y_grid = np.linspace(lo, hi, 220)
        dens = kde(y_grid)
        dens = dens / dens.max() * violin_w
        v_anchor = pos - 0.045
        ax.fill_betweenx(y_grid, v_anchor - dens, v_anchor, facecolor=col, alpha=0.30, edgecolor=dark, lw=1.0, zorder=2)
        ax.boxplot(
            [vals], positions=[pos], widths=box_w, patch_artist=True, showfliers=False,
            boxprops=dict(facecolor=col, edgecolor=dark, lw=1.0, alpha=0.88),
            medianprops=dict(color='white', lw=1.9),
            whiskerprops=dict(color=dark, lw=1.0),
            capprops=dict(color=dark, lw=1.0),
            zorder=4,
        )
        jit = pos + jit_center + rng.uniform(-jit_half, jit_half, size=len(vals))
        ax.scatter(jit, vals, s=pt_size, color=col, alpha=0.72, edgecolors='white', lw=0.35, zorder=3)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.grid(axis='y', ls='--', lw=0.5, color=C_GRID, alpha=0.55, zorder=0)
    ax.set_axisbelow(True)


def main():
    set_ieee_rc()
    iw_sub = pd.read_csv(IOWA_SUB_DIR / 'iowa_denqr_pd_subtypes.csv')
    iw_clin = pd.read_csv(IOWA_SUB_DIR / 'z24_oof_subtypes_clinical_profile.csv').set_index('variable')
    iw_axes = pd.read_csv(IOWA_SUB_DIR / 'continuous_axes_summary.csv').set_index('axis')

    tv_sub = pd.read_csv(TV_SUB_DIR / 'telaviv_denqr_pd_subtypes.csv')
    tv_prof = pd.read_csv(TV_SUB_DIR / 'telaviv_denqr_subtypes_clinical_profile.csv')
    tv_prof_b = tv_prof[tv_prof['assignment'] == 'B_Iowa_Centroids_WithinTV_Resid'].set_index('variable')
    tv_cont = pd.read_csv(TV_SUB_DIR / 'telaviv_denqr_continuous_axes_clinical.csv').set_index(['axis', 'clinical_var'])

    iw_s0_m = iw_sub[iw_sub['subtype_sd_oof_consensus'] == 0]['MOCA'].dropna().to_numpy()
    iw_s1_m = iw_sub[iw_sub['subtype_sd_oof_consensus'] == 1]['MOCA'].dropna().to_numpy()
    iw_d = float(iw_clin.loc['MoCA', 'adj_agesex_d'])
    iw_p = float(iw_clin.loc['MoCA', 'adj_agesex_perm_p'])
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
    tv_c_p = float(tv_prof_b.loc['CTT_sec', 'perm_p'])
    tv_u_g = float(tv_prof_b.loc['UPDRS_III', 'hedges_g'])
    tv_u_p = float(tv_prof_b.loc['UPDRS_III', 'perm_p'])
    tv_ar_ctt = float(tv_cont.loc[('Iowa_S1_margin_B', 'ctt'), 'adj_r'])
    tv_ap_ctt = float(tv_cont.loc[('Iowa_S1_margin_B', 'ctt'), 'adj_perm_p'])
    tv_ar_up = float(tv_cont.loc[('Iowa_S1_margin_B', 'updrs_part_iii'), 'adj_r'])
    tv_ap_up = float(tv_cont.loc[('Iowa_S1_margin_B', 'updrs_part_iii'), 'adj_perm_p'])

    fig = plt.figure(figsize=(10.5, 5.15), dpi=300, facecolor='white')
    axA = fig.add_axes([0.072, 0.595, 0.370, 0.325])
    axB = fig.add_axes([0.555, 0.595, 0.430, 0.325])
    axC1 = fig.add_axes([0.072, 0.090, 0.160, 0.295])
    axC2 = fig.add_axes([0.305, 0.090, 0.160, 0.295])
    axD = fig.add_axes([0.555, 0.090, 0.430, 0.325])
    rng = np.random.default_rng(7)

    # Panel (a)
    axA.axhline(26.0, color='#616A6B', ls='--', lw=1.0, zorder=1)
    axA.text(1.70, 26.6, 'MCI < 26', fontsize=10.3, color='#566573', ha='right', va='bottom', style='italic',
             bbox=dict(fc='white', ec='none', alpha=0.88, pad=0.4), zorder=5)
    draw_raincloud_pair(axA, iw_s0_m, iw_s1_m, rng, y_clip=(7.5, 30.0), pt_size=26.0)
    draw_bracket(axA, 0.0, 1.0, y=30.8, h=0.80, text=rf'$d = -{abs(iw_d):.2f},\ P = {iw_p:.4f}$', fs=11.2)
    axA.set_xticks([0, 1])
    axA.set_xticklabels(['S0', 'S1'], fontsize=11.8, fontweight='bold')
    axA.get_xticklabels()[0].set_color(C_S0_DARK)
    axA.get_xticklabels()[1].set_color(C_S1_DARK)
    axA.set_xlim(-0.44, 1.72)
    axA.set_ylim(7.5, 35.8)
    axA.set_yticks([10, 15, 20, 25, 30])
    axA.tick_params(axis='y', labelsize=11.2)
    axA.set_ylabel('MoCA score', fontsize=12.0, fontweight='bold', labelpad=4)
    axA.set_title('Iowa: cognitive stratification', fontsize=12.6, fontweight='bold', pad=10)

    # Panel (b)
    iw_lbl = iw_sub['subtype_sd_oof_consensus'].to_numpy()
    iw_x = iw_sub['dual_cognitive_axis'].to_numpy()
    iw_mo = iw_sub['MOCA'].to_numpy()
    iw_up = iw_sub['UPDRS'].to_numpy()

    axB.axhline(26.0, color='#B2BABB', ls=':', lw=0.90, zorder=1)
    for lv, lname, col in [(0, 'S0', C_S0), (1, 'S1', C_S1)]:
        m = iw_lbl == lv
        axB.scatter(iw_x[m], iw_mo[m], s=32, color=col, alpha=0.88, edgecolors='white', lw=0.45, label=lname, zorder=4)
    xg_iw = np.linspace(iw_x.min() - 0.25, iw_x.max() + 0.25, 140)
    yg_iw, ylo_iw, yhi_iw = fit_line_ci(iw_x, iw_mo, xg_iw)
    axB.plot(xg_iw, yg_iw, color=C_DARK, lw=1.8, zorder=5)
    axB.fill_between(xg_iw, ylo_iw, yhi_iw, color='#566573', alpha=0.14, zorder=2)

    axB.text(0.03, 0.94, rf'Adj $r = -{abs(r_adj):.2f},\ P = {p_adj:.4f}$', transform=axB.transAxes,
             fontsize=11.2, fontweight='bold', va='top', ha='left', color=C_DARK, zorder=6)
    axB.set_xlim(iw_x.min() - 0.45, iw_x.max() + 0.55)
    axB.set_ylim(7.5, 39.5)
    axB.set_yticks([10, 15, 20, 25, 30])
    axB.tick_params(labelsize=11.2)
    axB.set_xlabel('Dual cognitive axis (z)', fontsize=11.8, labelpad=3)
    axB.set_ylabel('MoCA score', fontsize=12.0, fontweight='bold', labelpad=4)
    axB.set_title('Iowa: cognitive axis', fontsize=12.6, fontweight='bold', pad=10)
    axB.spines['top'].set_visible(False)
    axB.spines['right'].set_visible(False)
    axB.grid(axis='y', ls='--', lw=0.5, color=C_GRID, alpha=0.55, zorder=0)
    axB.set_axisbelow(True)
    leg_b = axB.legend(
        loc='lower left', frameon=True, facecolor='white', edgecolor='#D5D8DC',
        framealpha=0.96, fontsize=11.0, ncol=2, columnspacing=0.9,
        handletextpad=0.28, borderpad=0.30, borderaxespad=0.35,
    )
    leg_b.get_frame().set_linewidth(0.85)

    axB_in = axB.inset_axes([0.625, 0.61, 0.360, 0.34], zorder=7)
    axB_in.set_facecolor('white')
    axB_in.scatter(iw_x[iw_lbl == 0], iw_up[iw_lbl == 0], s=14, color=C_S0, alpha=0.80, edgecolors='none')
    axB_in.scatter(iw_x[iw_lbl == 1], iw_up[iw_lbl == 1], s=14, color=C_S1, alpha=0.80, edgecolors='none')
    yg_u, _, _ = fit_line_ci(iw_x, iw_up, xg_iw)
    axB_in.plot(xg_iw, yg_u, color='#444444', lw=1.2, ls='--')
    axB_in.set_xlim(iw_x.min() - 0.45, iw_x.max() + 0.55)
    axB_in.set_ylim(-1.0, 31.0)
    axB_in.set_xticks([-2, 0, 2, 4])
    axB_in.set_yticks([0, 15, 30])
    axB_in.set_title(rf'UPDRS: $r={r_up:.2f},\ P={p_up:.2f}$', fontsize=10.2, pad=3.0, color='#222222',
                     bbox=dict(fc='white', ec='none', alpha=0.92, pad=0.4))
    axB_in.set_ylabel('UPDRS', fontsize=10.0, labelpad=2.0)
    axB_in.tick_params(labelsize=9.8, length=2.8, pad=1.8)
    for sp in ('top', 'right'):
        axB_in.spines[sp].set_visible(False)
    for sp in ('left', 'bottom'):
        axB_in.spines[sp].set_color('#888888'); axB_in.spines[sp].set_linewidth(0.85)

    # Panel (c): Tel Aviv Executive speed & Motor severity
    draw_raincloud_pair(axC1, tv_s0_ctt, tv_s1_ctt, rng, y_clip=(20.0, None), pt_size=20.0)
    draw_bracket(axC1, 0.0, 1.0, y=366.0, h=12.0, text=rf'$g=+{tv_c_g:.2f},\ P={tv_c_p:.3f}$', fs=10.3)
    axC1.set_xticks([0, 1]); axC1.set_xticklabels(['S0', 'S1'], fontsize=11.6, fontweight='bold')
    axC1.get_xticklabels()[0].set_color(C_S0_DARK); axC1.get_xticklabels()[1].set_color(C_S1_DARK)
    axC1.set_xlim(-0.48, 1.48); axC1.set_ylim(20.0, 448.0); axC1.set_yticks([50, 150, 250, 350])
    axC1.tick_params(axis='y', labelsize=11.0)
    axC1.set_ylabel('Color Trails Test (s)', fontsize=11.8, fontweight='bold', labelpad=3)
    axC1.set_title('Executive speed', fontsize=11.4, pad=4, color='#2C3E50', fontweight='bold')

    draw_raincloud_pair(axC2, tv_s0_up3, tv_s1_up3, rng, y_clip=(0.0, None), pt_size=20.0)
    draw_bracket(axC2, 0.0, 1.0, y=60.5, h=2.1, text=rf'$g=+{tv_u_g:.2f},\ P={tv_u_p:.3f}$', fs=10.3)
    axC2.set_xticks([0, 1]); axC2.set_xticklabels(['S0', 'S1'], fontsize=11.6, fontweight='bold')
    axC2.get_xticklabels()[0].set_color(C_S0_DARK); axC2.get_xticklabels()[1].set_color(C_S1_DARK)
    axC2.set_xlim(-0.48, 1.48); axC2.set_ylim(-2.0, 75.5); axC2.set_yticks([0, 15, 30, 45, 60])
    axC2.tick_params(axis='y', labelsize=11.0)
    axC2.set_ylabel('UPDRS-III score', fontsize=11.8, fontweight='bold', labelpad=3)
    axC2.set_title('Motor severity', fontsize=11.4, pad=4, color='#2C3E50', fontweight='bold')

    # Panel (d): Tel Aviv severity axis
    ok_ctt = tv_sub['ctt'].notna() & tv_sub['Iowa_S1_margin_B'].notna()
    tv_x_ctt = tv_sub.loc[ok_ctt, 'Iowa_S1_margin_B'].to_numpy()
    tv_y_ctt = tv_sub.loc[ok_ctt, 'ctt'].to_numpy()
    tv_g_ctt = tv_sub.loc[ok_ctt, 'subtype_B_iowa_centroids'].to_numpy(int)

    axD.axvline(0.0, color='#95A5A6', ls=':', lw=0.95, zorder=1)
    for lv, lname, col in [(0, 'S0', C_S0), (1, 'S1', C_S1)]:
        m = tv_g_ctt == lv
        axD.scatter(tv_x_ctt[m], tv_y_ctt[m], s=32, color=col, alpha=0.88, edgecolors='white', lw=0.45, label=lname, zorder=4)
    xg_tv = np.linspace(tv_x_ctt.min() - 0.18, tv_x_ctt.max() + 0.18, 140)
    yg_tv, ylo_tv, yhi_tv = fit_line_ci(tv_x_ctt, tv_y_ctt, xg_tv)
    axD.plot(xg_tv, yg_tv, color=C_DARK, lw=1.8, zorder=5)
    axD.fill_between(xg_tv, ylo_tv, yhi_tv, color='#566573', alpha=0.14, zorder=2)

    axD.text(0.985, 0.805, rf'Adj $r = +{tv_ar_ctt:.2f},\ P = {tv_ap_ctt:.3f}$', transform=axD.transAxes,
             fontsize=11.2, fontweight='bold', va='top', ha='right', color=C_DARK, zorder=6)
    axD.set_xlim(tv_x_ctt.min() - 0.35, tv_x_ctt.max() + 0.35)
    axD.set_ylim(5.0, 485.0)
    axD.set_yticks([50, 150, 250, 350])
    axD.tick_params(labelsize=11.2)
    axD.set_xlabel(r'Locked S1 proximity score ($d_0 - d_1$)', fontsize=11.8, labelpad=3)
    axD.set_ylabel('Color Trails Test (s)', fontsize=12.0, fontweight='bold', labelpad=4)
    axD.set_title('Tel Aviv: severity axis', fontsize=12.6, fontweight='bold', pad=10)
    axD.spines['top'].set_visible(False)
    axD.spines['right'].set_visible(False)
    axD.grid(axis='y', ls='--', lw=0.5, color=C_GRID, alpha=0.55, zorder=0)
    axD.set_axisbelow(True)
    leg_d = axD.legend(
        loc='upper right', bbox_to_anchor=(0.99, 1.00), frameon=True,
        facecolor='white', edgecolor='#D5D8DC', framealpha=0.96,
        fontsize=11.0, ncol=2, columnspacing=0.9,
        handletextpad=0.28, borderpad=0.30, borderaxespad=0.15,
    )
    leg_d.get_frame().set_linewidth(0.85)

    ok_up = tv_sub['updrs_part_iii'].notna() & tv_sub['Iowa_S1_margin_B'].notna()
    tv_x_up = tv_sub.loc[ok_up, 'Iowa_S1_margin_B'].to_numpy()
    tv_y_up = tv_sub.loc[ok_up, 'updrs_part_iii'].to_numpy()
    tv_g_up = tv_sub.loc[ok_up, 'subtype_B_iowa_centroids'].to_numpy(int)

    axD_in = axD.inset_axes([0.145, 0.56, 0.355, 0.34], zorder=7)
    axD_in.set_facecolor('white')
    axD_in.axvline(0.0, color='#BDC3C7', ls=':', lw=0.85, zorder=1)
    axD_in.scatter(tv_x_up[tv_g_up == 0], tv_y_up[tv_g_up == 0], s=14, color=C_S0, alpha=0.80, edgecolors='none', zorder=3)
    axD_in.scatter(tv_x_up[tv_g_up == 1], tv_y_up[tv_g_up == 1], s=14, color=C_S1, alpha=0.80, edgecolors='none', zorder=3)
    xg_u2 = np.linspace(tv_x_up.min() - 0.15, tv_x_up.max() + 0.15, 100)
    yg_u2, ylo_u2, yhi_u2 = fit_line_ci(tv_x_up, tv_y_up, xg_u2)
    axD_in.plot(xg_u2, yg_u2, color=C_DARK, lw=1.25, zorder=4)
    axD_in.fill_between(xg_u2, ylo_u2, yhi_u2, color='#566573', alpha=0.14, zorder=2)
    axD_in.set_xlim(tv_x_up.min() - 0.30, tv_x_up.max() + 0.30)
    axD_in.set_ylim(-2.0, 62.0)
    axD_in.set_yticks([0, 20, 40, 60])
    axD_in.set_title(rf'UPDRS-III: $r=+{tv_ar_up:.2f},\ P={tv_ap_up:.3f}$', loc='left', fontsize=9.8, pad=4.5, fontweight='bold', color=C_DARK,
                     bbox=dict(fc='white', ec='none', alpha=0.92, pad=0.3))
    axD_in.set_ylabel('UPDRS-III', fontsize=9.0, labelpad=1.8)
    axD_in.tick_params(labelsize=9.6, length=2.8, pad=1.8)
    for sp in ('top', 'right'):
        axD_in.spines[sp].set_visible(False)
    for sp in ('left', 'bottom'):
        axD_in.spines[sp].set_color('#888888'); axD_in.spines[sp].set_linewidth(0.85)

    fig.text(0.010, 0.950, '(a)', fontsize=13.8, fontweight='bold', va='bottom', ha='left')
    fig.text(0.492, 0.950, '(b)', fontsize=13.8, fontweight='bold', va='bottom', ha='left')
    fig.text(0.010, 0.440, '(c)', fontsize=13.8, fontweight='bold', va='bottom', ha='left')
    fig.text(0.492, 0.440, '(d)', fontsize=13.8, fontweight='bold', va='bottom', ha='left')
    fig.text(0.268, 0.440, 'Tel Aviv: clinical stratification', ha='center', va='bottom', fontsize=12.6, fontweight='bold', color=C_DARK)

    out_png = FIG_DIR / 'fig7_clinical_stratification.png'
    out_pdf = FIG_DIR / 'fig7_clinical_stratification.pdf'
    fig.savefig(out_png, dpi=300, bbox_inches='tight', pad_inches=0.06, facecolor='white')
    fig.savefig(out_pdf, bbox_inches='tight', pad_inches=0.06, facecolor='white')
    plt.close(fig)
    print(f'Saved: {out_png}')
    print(f'Saved: {out_pdf}')


if __name__ == '__main__':
    main()
