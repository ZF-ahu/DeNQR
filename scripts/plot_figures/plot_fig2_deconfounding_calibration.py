"""Generate IEEE TNSRE-compliant Figure 1 v2: Site Deconfounding, Demographic Deconfounding, & Cross-Site Calibration
  fig1_deconfounding_calibration_v2.{png,pdf}

DOES NOT overwrite the original fig1_deconfounding_calibration.{png,pdf}.
Upgrades vs v1:
  - Unified model name 'DeNQR' across all three legends (zero Site-Adjusted C-NQR leftovers).
  - IEEE parenthesized panel labels (a), (b), (c), top-aligned, with short 3-word sentence-case titles.
  - Panel (a): removed the gray Max site |bias| box and y-tick sample-size parentheses (moved to Caption).
  - Panel (b): kept concise 'FDR: 25 -> 0' and 'FDR: 17 -> 0'; removed redundant '/ 128' and 'Max |r|' line.
  - Panel (c): removed x-tick sample-size parentheses; enlarged bar-top numbers & legend for 18.2 cm print legibility.
  - Unified Morandi palette (#2B5B84 navy, #3E8E87 muted teal, #8E9AA6 slate gray).
"""
import json
from pathlib import Path

from denqr.config import load_config, resolve_path

_CFG = load_config()

import matplotlib
matplotlib.use('Agg')
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
from scipy.stats import pearsonr

SD_DIR = resolve_path(_CFG['paths']['denqr_artifacts_dir'])
NORM_DIR = resolve_path(_CFG['paths']['normative_reference_dir'])
SD_OUT = resolve_path(_CFG['paths']['results_dir'])
FIG_DIR = SD_OUT / 'sci_figures'
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial', 'DejaVu Sans'],
    'font.size': 10.5,
    'axes.edgecolor': '#2C3E50',
    'axes.linewidth': 0.95,
    'xtick.major.width': 0.9,
    'ytick.major.width': 0.9,
    'xtick.color': '#222222',
    'ytick.color': '#222222',
    'axes.labelcolor': '#1A1A1A',
    'text.color': '#1A1A1A',
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
    'mathtext.default': 'regular',
})

C_PRI = '#2B5B84'     # Unified steel navy (DeNQR 128D)
C_TEAL = '#3E8E87'    # Unified muted teal (DeNQR 24D)
C_GRAY = '#8E9AA6'    # Slate gray (Raw / Pooled)
C_GRID = '#D5D8DC'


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
    hist_df = pd.read_csv(SD_OUT / 'healthy_historical_comparison.csv')

    manifest = pd.read_csv(NORM_DIR / 'selected_manifest.csv')
    spec128 = json.loads((SD_DIR / 'fusion128_sitedeconf' / 'refit' / 'model.json').read_text(encoding='utf-8'))
    feat128 = spec128['features']
    h128_df = pd.read_csv(NORM_DIR / 'healthy_inputs_fusion128.csv')
    raw_h128 = h128_df[feat128].to_numpy(dtype=np.float64)
    fit_mask = manifest['feature_role'].eq('healthy_fit').to_numpy()
    hist_mask = manifest['feature_role'].eq('healthy_historical').to_numpy()
    m128, s128 = raw_h128[fit_mask].mean(axis=0), raw_h128[fit_mask].std(axis=0)

    X_hist = ((raw_h128 - m128) / s128)[hist_mask]
    Z_hist = np.load(SD_DIR / 'fusion128_sitedeconf' / 'refit' / 'historical_deviations.npz', allow_pickle=False)['z'].astype(np.float64)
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

    fig = plt.figure(figsize=(13.6, 4.45), dpi=300, facecolor='white')
    # Explicit clean layout guaranteeing zero overlap & aligned headers
    axA = fig.add_axes([0.080, 0.150, 0.255, 0.720])
    axB = fig.add_axes([0.405, 0.150, 0.220, 0.650])
    axC = fig.add_axes([0.695, 0.150, 0.290, 0.650])

    # =========================================================================
    # Panel (a): Site bias removal
    # =========================================================================
    sites = ['CHBMP', 'TDBRAIN', 'MCEF', 'Dortmund']
    y_pos = np.arange(len(sites))

    for idx in range(len(sites)):
        if idx % 2 == 0:
            axA.axhspan(idx - 0.44, idx + 0.44, color='#F4F6F7', alpha=0.85, zorder=0)

    for offset, dim_lbl, mk, lw, col_sd in [
        (0.15, '128D', 'o', 2.1, C_PRI),
        (-0.15, '24D', 's', 1.8, C_TEAL),
    ]:
        sub = hist_df[hist_df['dim'] == dim_lbl]
        for idx, sname in enumerate(sites):
            v_orig = float(sub[(sub['site'] == sname) & (sub['model'] == 'Original_Pooled')]['mean_abs_feature_bias'].iloc[0])
            v_sd = float(sub[(sub['site'] == sname) & (sub['model'] == 'SiteDeconf')]['mean_abs_feature_bias'].iloc[0])
            yp = idx + offset
            axA.plot(
                [v_orig, v_sd], [yp, yp],
                color='#5D6D7E' if dim_lbl == '128D' else '#95A5A6',
                lw=lw, zorder=2, solid_capstyle='round',
            )
            axA.scatter([v_orig], [yp], color=C_GRAY, marker=mk, s=58, zorder=4, edgecolors='white', linewidths=0.7)
            axA.scatter([v_sd], [yp], color=col_sd, marker=mk, s=64, zorder=5, edgecolors='white', linewidths=0.7)

    axA.set_yticks(y_pos)
    axA.set_yticklabels(sites, fontsize=10.6)
    axA.set_ylim(-0.55, 3.60)
    axA.invert_yaxis()
    axA.set_xlabel(r'Mean $|\mathrm{site\ bias}|$ ($z$)', fontsize=11.0)
    axA.set_xlim(0.05, 0.49)
    axA.set_xticks([0.1, 0.2, 0.3, 0.4, 0.5])
    axA.spines['top'].set_visible(False)
    axA.spines['right'].set_visible(False)
    axA.grid(axis='x', linestyle='--', lw=0.55, color=C_GRID, alpha=0.65, zorder=1)
    axA.set_axisbelow(True)

    leg_a = [
        plt.Line2D([0], [0], marker='o', color='w', markerfacecolor=C_GRAY, markersize=7.0, label='Pooled (128D)'),
        plt.Line2D([0], [0], marker='o', color='w', markerfacecolor=C_PRI, markersize=7.0, label='DeNQR (128D)'),
        plt.Line2D([0], [0], marker='s', color='w', markerfacecolor=C_GRAY, markersize=6.4, label='Pooled (24D)'),
        plt.Line2D([0], [0], marker='s', color='w', markerfacecolor=C_TEAL, markersize=6.4, label='DeNQR (24D)'),
    ]
    axA.legend(
        handles=leg_a, loc='lower right', frameon=True, facecolor='white',
        edgecolor='#D5D8DC', framealpha=0.96, fontsize=9.0, ncol=1,
        handletextpad=0.4, borderpad=0.40, labelspacing=0.34,
    )

    # =========================================================================
    # Panel (b): Demographic deconfounding
    # =========================================================================
    pairs_b = [
        (abs_a_raw, abs_a_sd, rf'FDR: {fdr_a_raw} $\rightarrow$ {fdr_a_sd}'),
        (abs_s_raw, abs_s_sd, rf'FDR: {fdr_s_raw} $\rightarrow$ {fdr_s_sd}'),
    ]
    offsets = [-0.18, 0.18]
    for g_idx, (vals_raw, vals_cnq, lbl) in enumerate(pairs_b):
        cx = float(g_idx)
        for k_idx, (vals, col, side) in enumerate([(vals_raw, C_GRAY, 'low'), (vals_cnq, C_PRI, 'high')]):
            pos = cx + offsets[k_idx]
            vp = axB.violinplot([vals], positions=[pos], widths=0.34,
                                showmeans=False, showmedians=False, showextrema=False)
            body = vp['bodies'][0]
            m = np.mean(body.get_paths()[0].vertices[:, 0])
            if side == 'low':
                body.get_paths()[0].vertices[:, 0] = np.clip(body.get_paths()[0].vertices[:, 0], -np.inf, m)
            else:
                body.get_paths()[0].vertices[:, 0] = np.clip(body.get_paths()[0].vertices[:, 0], m, np.inf)
            body.set_facecolor(col)
            body.set_edgecolor(col)
            body.set_alpha(0.30)
            body.set_linewidth(0.95)

            box_pos = pos + (0.052 if side == 'low' else -0.052)
            axB.boxplot(
                [vals], positions=[box_pos], widths=0.088, patch_artist=True, showfliers=False,
                boxprops=dict(facecolor=col, edgecolor='#2C3E50', linewidth=0.85, alpha=0.88),
                medianprops=dict(color='white', linewidth=1.5),
                whiskerprops=dict(color='#333333', linewidth=0.85),
                capprops=dict(color='#333333', linewidth=0.85),
                zorder=3,
            )
            axB.scatter([box_pos], [np.mean(vals)], color='#111111', s=18,
                        edgecolors='white', lw=0.45, zorder=5)

        y_max = max(float(np.max(vals_raw)), float(np.max(vals_cnq)))
        y_br = y_max + 0.025
        x1, x2 = cx + offsets[0] + 0.052, cx + offsets[1] - 0.052
        axB.plot([x1, x1, x2, x2], [y_br - 0.012, y_br, y_br, y_br - 0.012], color='#2C3E50', lw=0.95)
        axB.text(cx, y_br + 0.012, lbl, ha='center', va='bottom', fontsize=9.8, fontweight='bold', color='#1A1A1A')

    axB.set_xticks([0, 1])
    axB.set_xticklabels(['Age | Sex', 'Sex | Age'], fontsize=10.6)
    axB.set_ylim(0.0, 0.51)
    axB.set_yticks([0.0, 0.1, 0.2, 0.3, 0.4, 0.5])
    axB.set_xlim(-0.62, 1.62)
    axB.set_ylabel(r'Partial $|r|$', fontsize=11.0, fontweight='bold')
    axB.set_xlabel('Covariate', fontsize=11.0)
    axB.spines['top'].set_visible(False)
    axB.spines['right'].set_visible(False)
    axB.grid(axis='y', linestyle='--', linewidth=0.55, color=C_GRID, alpha=0.65, zorder=0)
    axB.set_axisbelow(True)

    posB = axB.get_position()
    leg_b = [
        Patch(facecolor=C_GRAY, edgecolor='#2C3E50', lw=0.7, alpha=0.82, label='Raw'),
        Patch(facecolor=C_PRI, edgecolor='#2C3E50', lw=0.7, alpha=0.88, label='DeNQR'),
    ]
    fig.legend(
        handles=leg_b, loc='lower center', bbox_to_anchor=(0.5 * (posB.x0 + posB.x1), posB.y1 + 0.015),
        ncol=2, frameon=False, fontsize=9.8, handlelength=1.25, columnspacing=1.2,
    )

    # =========================================================================
    # Panel (c): Cross-site 95% coverage
    # =========================================================================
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

    x_c = np.array([0.0, 1.25, 2.25, 3.25, 4.25])
    bw = 0.37

    axC.axhspan(93.0, 97.0, color='#D5F5E3', alpha=0.40, zorder=0)
    axC.axhline(95.0, color='#1C2833', ls='--', lw=1.1, zorder=2)
    axC.axvline(0.625, color='#BDC3C7', ls=':', lw=1.0, zorder=1)

    bars_128 = axC.bar(x_c - bw / 2, cov_128, width=bw, color=C_PRI, alpha=0.90,
                       edgecolor='#2C3E50', linewidth=0.8, zorder=3)
    bars_24 = axC.bar(x_c + bw / 2, cov_24, width=bw, color=C_TEAL, alpha=0.90,
                      edgecolor='#2C3E50', linewidth=0.8, zorder=3)

    halo = [pe.withStroke(linewidth=2.4, foreground='#EEF9F2')]
    for b1, v1, b2, v2 in zip(bars_128, cov_128, bars_24, cov_24):
        t1 = axC.text(b1.get_x() + b1.get_width() / 2, v1 + 0.26, f'{v1:.1f}',
                      ha='center', va='bottom', fontsize=8.3, fontweight='bold', color=C_PRI, zorder=6)
        t2 = axC.text(b2.get_x() + b2.get_width() / 2, v2 + 0.26, f'{v2:.1f}',
                      ha='center', va='bottom', fontsize=8.3, fontweight='bold', color='#24635D', zorder=6)
        if 93.8 <= v1 <= 95.3:
            t1.set_path_effects(halo)
        if 93.8 <= v2 <= 95.3:
            t2.set_path_effects(halo)

    axC.set_xticks(x_c)
    axC.set_xticklabels([gl for _, gl in groups_c], fontsize=9.8)
    axC.set_xlim(-0.55, 4.82)
    axC.set_ylim(84.0, 100.5)
    axC.set_yticks([85, 90, 95, 100])
    axC.set_ylabel('Empirical 95% coverage (%)', fontsize=11.0, fontweight='bold')
    axC.set_xlabel('Held-out cohort', fontsize=11.0)
    axC.spines['top'].set_visible(False)
    axC.spines['right'].set_visible(False)
    axC.grid(axis='y', linestyle='--', lw=0.55, color=C_GRID, alpha=0.65, zorder=1)
    axC.set_axisbelow(True)

    posC = axC.get_position()
    leg_c = [
        Patch(facecolor=C_PRI, edgecolor='#2C3E50', lw=0.7, alpha=0.90, label='DeNQR (128D)'),
        Patch(facecolor=C_TEAL, edgecolor='#2C3E50', lw=0.7, alpha=0.90, label='DeNQR (24D)'),
        plt.Line2D([0], [0], color='#1C2833', ls='--', lw=1.15, label='Nominal 95%'),
    ]
    fig.legend(
        handles=leg_c, loc='lower center', bbox_to_anchor=(0.5 * (posC.x0 + posC.x1), posC.y1 + 0.015),
        ncol=3, frameon=False, fontsize=8.9, handlelength=1.15, columnspacing=0.95, handletextpad=0.35,
    )

    # Pixel-aligned panel titles & parenthesized IEEE labels (a), (b), (c)
    pA = axA.get_position()
    title_y = pA.y1 + 0.032
    letter_y = pA.y1 + 0.032

    fig.text(0.5 * (pA.x0 + pA.x1), title_y, 'Site bias removal', ha='center', va='bottom', fontsize=12.0, fontweight='bold')
    fig.text(0.5 * (posB.x0 + posB.x1), title_y, 'Demographic deconfounding', ha='center', va='bottom', fontsize=12.0, fontweight='bold')
    fig.text(0.5 * (posC.x0 + posC.x1), title_y, 'Cross-site 95% coverage', ha='center', va='bottom', fontsize=12.0, fontweight='bold')

    fig.text(0.012, letter_y, '(a)', fontsize=13.0, fontweight='bold', va='bottom', ha='left')
    fig.text(0.352, letter_y, '(b)', fontsize=13.0, fontweight='bold', va='bottom', ha='left')
    fig.text(0.642, letter_y, '(c)', fontsize=13.0, fontweight='bold', va='bottom', ha='left')

    stem = 'fig1_deconfounding_calibration_v2'
    out_png = FIG_DIR / f'{stem}.png'
    out_pdf = FIG_DIR / f'{stem}.pdf'

    fig.savefig(out_png, dpi=300, bbox_inches='tight', facecolor='white')
    fig.savefig(out_pdf, bbox_inches='tight', facecolor='white')
    plt.close(fig)


if __name__ == '__main__':
    main()
