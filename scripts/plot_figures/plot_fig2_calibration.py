"""Generate Fig. 2: Multi-site normative calibration on the reserved healthy test split (N = 163).

Outputs:
  fig2_calibration.{png,pdf}
"""
from __future__ import annotations

import json

from denqr.config import load_config, resolve_path

_CFG = load_config()

import matplotlib
matplotlib.use('Agg')
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
from scipy.stats import pearsonr

SD_DIR = resolve_path(_CFG['paths']['denqr_artifacts_dir'])
NORM_DIR = resolve_path(_CFG['paths']['normative_reference_dir'])
SD_OUT = resolve_path(_CFG['paths']['results_dir'])
FIG_DIR = resolve_path(_CFG['paths']['figures_output_dir'])
FIG_DIR.mkdir(parents=True, exist_ok=True)

C_PRI = '#2B5B84'       # Steel navy (DeNQR 128D)
C_TEAL = '#3E8E87'      # Muted teal (DeNQR 24D)
C_TEAL_DARK = '#24635D'
C_GRAY = '#8E9AA6'      # Slate gray (Raw / Pooled)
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


def partial_corr_with_p(Y, x, cov):
    C = np.column_stack([np.ones(len(cov)), cov])
    Yr = Y - C @ np.linalg.lstsq(C, Y, rcond=None)[0]
    xr = x - C @ np.linalg.lstsq(C, x, rcond=None)[0]
    rs, ps = zip(*[pearsonr(Yr[:, j], xr) for j in range(Y.shape[1])])
    return np.asarray(rs, dtype=np.float64), np.asarray(ps, dtype=np.float64)


def bh_fdr(p):
    p = np.asarray(p, dtype=np.float64)
    o = np.argsort(p)
    q = np.clip(np.minimum.accumulate((p[o] * len(p) / np.arange(1, len(p) + 1))[::-1])[::-1], 0.0, 1.0)
    out = np.empty_like(q)
    out[o] = q
    return out


def main():
    set_ieee_rc()
    hist_df = pd.read_csv(SD_OUT / 'healthy_historical_comparison.csv')
    manifest = pd.read_csv(NORM_DIR / 'selected_manifest.csv')
    spec128 = json.loads((SD_DIR / 'denqr_128d' / 'model.json').read_text(encoding='utf-8'))
    feat128 = spec128['features']
    h128_df = pd.read_csv(NORM_DIR / 'healthy_inputs_fusion128.csv')
    raw_h128 = h128_df[feat128].to_numpy(dtype=np.float64)
    fit_mask = manifest['feature_role'].eq('healthy_fit').to_numpy()
    hist_mask = manifest['feature_role'].eq('healthy_historical').to_numpy()
    m128, s128 = raw_h128[fit_mask].mean(axis=0), raw_h128[fit_mask].std(axis=0)

    X_hist = ((raw_h128 - m128) / s128)[hist_mask]
    Z_hist = np.load(SD_DIR / 'denqr_128d' / 'heldout_deviations.npz', allow_pickle=False)['z'].astype(np.float64)
    age_hist = manifest.loc[hist_mask, 'age'].to_numpy(dtype=np.float64)
    sex_hist = (manifest.loc[hist_mask, 'sex'] == 'M').to_numpy(dtype=np.float64)

    ra_r, pa_r = partial_corr_with_p(X_hist, age_hist, sex_hist)
    ra_s, pa_s = partial_corr_with_p(Z_hist, age_hist, sex_hist)
    rs_r, ps_r = partial_corr_with_p(X_hist, sex_hist, age_hist)
    rs_s, ps_s = partial_corr_with_p(Z_hist, sex_hist, age_hist)

    abs_a_raw, abs_a_sd = np.abs(ra_r), np.abs(ra_s)
    abs_s_raw, abs_s_sd = np.abs(rs_r), np.abs(rs_s)
    fdr_a_raw, fdr_a_sd = int((bh_fdr(pa_r) < 0.05).sum()), int((bh_fdr(pa_s) < 0.05).sum())
    fdr_s_raw, fdr_s_sd = int((bh_fdr(ps_r) < 0.05).sum()), int((bh_fdr(ps_s) < 0.05).sum())

    fig = plt.figure(figsize=(10.5, 3.45), dpi=300, facecolor='white')
    axA = fig.add_axes([0.095, 0.210, 0.218, 0.610])
    axB = fig.add_axes([0.388, 0.210, 0.175, 0.540])
    axC = fig.add_axes([0.652, 0.210, 0.338, 0.540])

    # Panel (a): Site bias removal
    sites = ['CHBMP', 'TDBRAIN', 'MCEF', 'Dortmund']
    y_pos = np.arange(len(sites))
    for idx in range(len(sites)):
        if idx % 2 == 0:
            axA.axhspan(idx - 0.44, idx + 0.44, color='#F4F6F7', alpha=0.85, zorder=0)

    for offset, dim_lbl, mk, lw, ms_s, edge_lw, col_sd in [
        (0.16, '128D', 'o', 2.0, 38, 0.45, C_PRI),
        (-0.16, '24D', 's', 1.6, 26, 0.35, C_TEAL),
    ]:
        sub = hist_df[hist_df['dim'] == dim_lbl]
        for idx, sname in enumerate(sites):
            v_orig = float(sub[(sub['site'] == sname) & (sub['model'] == 'Original_Pooled')]['mean_abs_feature_bias'].iloc[0])
            v_sd = float(sub[(sub['site'] == sname) & (sub['model'] == 'SiteDeconf')]['mean_abs_feature_bias'].iloc[0])
            yp = idx + offset
            axA.plot([v_orig, v_sd], [yp, yp], color='#5D6D7E' if dim_lbl == '128D' else '#95A5A6',
                     lw=lw, zorder=2, solid_capstyle='round')
            axA.scatter([v_orig], [yp], color=C_GRAY, marker=mk, s=ms_s, zorder=4, edgecolors='white', linewidths=edge_lw)
            axA.scatter([v_sd], [yp], color=col_sd, marker=mk, s=ms_s, zorder=5, edgecolors='white', linewidths=edge_lw)

    axA.set_yticks(y_pos)
    axA.set_yticklabels(sites, fontsize=11.4)
    axA.set_ylim(-0.55, 3.65)
    axA.invert_yaxis()
    axA.set_xlabel(r'Mean $|\mathrm{site\ bias}|$ ($z$)', fontsize=11.8, labelpad=4)
    axA.set_xlim(0.05, 0.50)
    axA.set_xticks([0.1, 0.2, 0.3, 0.4, 0.5])
    axA.tick_params(axis='x', labelsize=11.0)
    axA.spines['top'].set_visible(False)
    axA.spines['right'].set_visible(False)
    axA.grid(axis='x', linestyle='--', lw=0.6, color=C_GRID, alpha=0.65, zorder=1)
    axA.set_axisbelow(True)

    leg_a = [
        Line2D([0], [0], marker='o', color='w', markerfacecolor=C_GRAY, markersize=6.0, label='Pooled (128D)'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor=C_PRI, markersize=6.0, label='DeNQR (128D)'),
        Line2D([0], [0], marker='s', color='w', markerfacecolor=C_GRAY, markersize=5.2, label='Pooled (24D)'),
        Line2D([0], [0], marker='s', color='w', markerfacecolor=C_TEAL, markersize=5.2, label='DeNQR (24D)'),
    ]
    axA.legend(
        handles=leg_a, loc='lower right', frameon=True, facecolor='white',
        edgecolor='#D5D8DC', framealpha=0.96, fontsize=10.2, ncol=1,
        handletextpad=0.35, borderpad=0.38, labelspacing=0.28, handlelength=1.1,
    )

    # Panel (b): Demographic deconfounding
    pairs_b = [
        (abs_a_raw, abs_a_sd, rf'FDR: {fdr_a_raw}$\rightarrow${fdr_a_sd}', 0.415),
        (abs_s_raw, abs_s_sd, rf'FDR: {fdr_s_raw}$\rightarrow${fdr_s_sd}', 0.460),
    ]
    offsets = [-0.18, 0.18]
    for g_idx, (vals_raw, vals_cnq, lbl, y_br) in enumerate(pairs_b):
        cx = float(g_idx) * 1.15
        for k_idx, (vals, col, side) in enumerate([(vals_raw, C_GRAY, 'low'), (vals_cnq, C_PRI, 'high')]):
            pos = cx + offsets[k_idx]
            vp = axB.violinplot([vals], positions=[pos], widths=0.34, showmeans=False, showmedians=False, showextrema=False)
            body = vp['bodies'][0]
            m = np.mean(body.get_paths()[0].vertices[:, 0])
            if side == 'low':
                body.get_paths()[0].vertices[:, 0] = np.clip(body.get_paths()[0].vertices[:, 0], -np.inf, m)
            else:
                body.get_paths()[0].vertices[:, 0] = np.clip(body.get_paths()[0].vertices[:, 0], m, np.inf)
            body.set_facecolor(col)
            body.set_edgecolor(col)
            body.set_alpha(0.30)
            body.set_linewidth(1.0)

            box_pos = pos + (0.052 if side == 'low' else -0.052)
            axB.boxplot(
                [vals], positions=[box_pos], widths=0.092, patch_artist=True, showfliers=False,
                boxprops=dict(facecolor=col, edgecolor='#2C3E50', linewidth=0.90, alpha=0.88),
                medianprops=dict(color='white', linewidth=1.6),
                whiskerprops=dict(color='#333333', linewidth=0.90),
                capprops=dict(color='#333333', linewidth=0.90),
                zorder=3,
            )
            axB.scatter([box_pos], [np.mean(vals)], color='#111111', s=20, edgecolors='white', lw=0.45, zorder=5)

        x1, x2 = cx + offsets[0] + 0.052, cx + offsets[1] - 0.052
        axB.plot([x1, x1, x2, x2], [y_br - 0.015, y_br, y_br, y_br - 0.015], color='#2C3E50', lw=1.05)
        axB.text(cx, y_br + 0.014, lbl, ha='center', va='bottom', fontsize=10.4, fontweight='bold', color='#1A1A1A')

    axB.set_xticks([0.0, 1.15])
    axB.set_xticklabels(['Age | Sex', 'Sex | Age'], fontsize=11.4)
    axB.set_ylim(0.0, 0.56)
    axB.set_yticks([0.0, 0.1, 0.2, 0.3, 0.4, 0.5])
    axB.tick_params(axis='y', labelsize=11.0)
    axB.set_xlim(-0.62, 1.78)
    axB.set_ylabel(r'Partial $|r|$', fontsize=11.8, fontweight='bold', labelpad=4)
    axB.set_xlabel('Covariate', fontsize=11.8, labelpad=4)
    axB.spines['top'].set_visible(False)
    axB.spines['right'].set_visible(False)
    axB.grid(axis='y', linestyle='--', linewidth=0.6, color=C_GRID, alpha=0.65, zorder=0)
    axB.set_axisbelow(True)

    posB = axB.get_position()
    leg_b = [
        Patch(facecolor=C_GRAY, edgecolor='#2C3E50', lw=0.75, alpha=0.82, label='Raw'),
        Patch(facecolor=C_PRI, edgecolor='#2C3E50', lw=0.75, alpha=0.88, label='DeNQR'),
    ]
    fig.legend(
        handles=leg_b, loc='lower center', bbox_to_anchor=(0.5 * (posB.x0 + posB.x1), posB.y1 + 0.020),
        ncol=2, frameon=False, fontsize=11.0, handlelength=1.25, columnspacing=1.1, handletextpad=0.4,
    )

    # Panel (c): Cross-site 95% coverage
    groups_c = [
        ('all', 'All'),
        ('CHBMP', 'CHBMP'),
        ('TDBRAIN', 'TDBRAIN'),
        ('MCEF', 'MCEF'),
        ('Dortmund', 'Dortmund'),
    ]
    cov_128 = [
        100.0 * float(hist_df[(hist_df['dim'] == '128D') & (hist_df['model'] == 'SiteDeconf') & (hist_df['site'] == sk)]['coverage95'].iloc[0])
        for sk, _ in groups_c
    ]
    cov_24 = [
        100.0 * float(hist_df[(hist_df['dim'] == '24D') & (hist_df['model'] == 'SiteDeconf') & (hist_df['site'] == sk)]['coverage95'].iloc[0])
        for sk, _ in groups_c
    ]

    x_c = np.array([0.0, 1.15, 2.30, 3.40, 4.50])
    bw = 0.37

    axC.axhspan(93.0, 97.0, color='#D5F5E3', alpha=0.45, zorder=0)
    axC.axhline(95.0, color='#1C2833', ls='--', lw=1.20, zorder=2)
    axC.axvline(0.575, color='#BDC3C7', ls=':', lw=1.0, zorder=1)

    bars_128 = axC.bar(x_c - bw / 2 - 0.015, cov_128, width=bw, color=C_PRI, alpha=0.92, edgecolor='#2C3E50', linewidth=0.85, zorder=3)
    bars_24 = axC.bar(x_c + bw / 2 + 0.015, cov_24, width=bw, color=C_TEAL, alpha=0.92, edgecolor='#2C3E50', linewidth=0.85, zorder=3)

    halo = [pe.withStroke(linewidth=2.6, foreground='#EEF9F2')]
    for b1, v1, b2, v2 in zip(bars_128, cov_128, bars_24, cov_24):
        t1 = axC.text(b1.get_x() + b1.get_width() / 2 - 0.02, v1 + 0.28, f'{v1:.1f}',
                      ha='center', va='bottom', fontsize=9.1, fontweight='bold', color=C_PRI, zorder=6)
        t2 = axC.text(b2.get_x() + b2.get_width() / 2 + 0.02, v2 + 0.28, f'{v2:.1f}',
                      ha='center', va='bottom', fontsize=9.1, fontweight='bold', color=C_TEAL_DARK, zorder=6)
        if 93.2 <= v1 <= 95.4:
            t1.set_path_effects(halo)
        if 93.2 <= v2 <= 95.4:
            t2.set_path_effects(halo)

    axC.set_xticks(x_c)
    axC.set_xticklabels([gl for _, gl in groups_c], fontsize=10.6)
    axC.set_xlim(-0.56, 5.10)
    axC.set_ylim(84.0, 100.8)
    axC.set_yticks([85, 90, 95, 100])
    axC.tick_params(axis='y', labelsize=11.0)
    axC.set_ylabel('Empirical 95% coverage (%)', fontsize=11.8, fontweight='bold', labelpad=4)
    axC.set_xlabel('Reserved cohort', fontsize=11.8, labelpad=4)
    axC.spines['top'].set_visible(False)
    axC.spines['right'].set_visible(False)
    axC.grid(axis='y', linestyle='--', lw=0.6, color=C_GRID, alpha=0.65, zorder=1)
    axC.set_axisbelow(True)

    posC = axC.get_position()
    leg_c = [
        Patch(facecolor=C_PRI, edgecolor='#2C3E50', lw=0.75, alpha=0.92, label='DeNQR (128D)'),
        Patch(facecolor=C_TEAL, edgecolor='#2C3E50', lw=0.75, alpha=0.92, label='DeNQR (24D)'),
        Line2D([0], [0], color='#1C2833', ls='--', lw=1.25, label='Nominal 95%'),
    ]
    fig.legend(
        handles=leg_c, loc='lower center', bbox_to_anchor=(0.5 * (posC.x0 + posC.x1), posC.y1 + 0.020),
        ncol=3, frameon=False, fontsize=10.0, handlelength=1.15, columnspacing=0.85, handletextpad=0.32,
    )

    pA = axA.get_position()
    title_y = pA.y1 + 0.048
    fig.text(0.5 * (pA.x0 + pA.x1), title_y, 'Site bias removal', ha='center', va='bottom', fontsize=12.6, fontweight='bold')
    fig.text(0.5 * (posB.x0 + posB.x1) - 0.010, title_y, 'Demographic deconfounding', ha='center', va='bottom', fontsize=12.0, fontweight='bold')
    fig.text(0.5 * (posC.x0 + posC.x1), title_y, 'Cross-site 95% coverage', ha='center', va='bottom', fontsize=12.6, fontweight='bold')

    fig.text(0.010, title_y, '(a)', fontsize=13.8, fontweight='bold', va='bottom', ha='left')
    fig.text(0.320, title_y, '(b)', fontsize=13.8, fontweight='bold', va='bottom', ha='left')
    fig.text(0.598, title_y, '(c)', fontsize=13.8, fontweight='bold', va='bottom', ha='left')

    out_png = FIG_DIR / 'fig2_calibration.png'
    out_pdf = FIG_DIR / 'fig2_calibration.pdf'
    fig.savefig(out_png, dpi=300, bbox_inches='tight', pad_inches=0.06, facecolor='white')
    fig.savefig(out_pdf, bbox_inches='tight', pad_inches=0.06, facecolor='white')
    plt.close(fig)
    print(f'Saved: {out_png}')
    print(f'Saved: {out_pdf}')


if __name__ == '__main__':
    main()
