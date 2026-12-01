"""Generate IEEE TNSRE-compliant Full-Cohort (N = 138) 2D EEG Window State-Space Occupancy Map v2:
  fig_window_trajectories_2d_v2.{png,pdf}

DOES NOT overwrite the original exemplar-based fig_window_trajectories_2d.{png,pdf}.
Upgrades vs v1:
  - Replaces 3 single exemplars with the ENTIRE Iowa cohort (N = 138: 45 HC / 56 PD S0 / 37 PD S1,
    all 6,900 2s windows + all 138 individual subject centroids), eliminating cherry-picking risk.
  - Strictly follows IEEE TNSRE minimal-text guidelines:
      * Parenthesized panel labels (a)-(d), single-line titles ('HC', 'PD S0', 'PD S1', 'Group overlay').
      * Zero boxed stat walls or gray subtitles inside panels (full quantitative stats in Caption).
      * Clean integer ticks (-5, 0, 5, 10) and print-scaled typography (>= 7.5 pt at 18.2 cm width).
      * Unified Morandi palette matching Figs. 4-5.
"""
from pathlib import Path

from denqr.config import load_config, resolve_path

_CFG = load_config()

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde, mannwhitneyu
from sklearn.decomposition import PCA

SD_SCRATCH = resolve_path(_CFG['paths']['denqr_artifacts_dir'])
SD_ARCHIVE = resolve_path(_CFG['paths']['results_dir'])
OUT_DIR = SD_ARCHIVE / 'sci_figures'
OUT_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial', 'DejaVu Sans'],
    'font.size': 10.8,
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


def kde_highest_density_levels(Z_grid: np.ndarray, probs=(0.50, 0.80)):
    flat = np.sort(Z_grid.ravel())[::-1]
    cdf = np.cumsum(flat)
    cdf /= cdf[-1]
    levels = []
    for p in probs:
        idx = np.searchsorted(cdf, p)
        levels.append(float(flat[min(idx, len(flat) - 1)]))
    return sorted(levels)  # ascending


def draw_healthy_bg(ax, XX, YY, ZZ, lvls, zmax):
    lvl_95, lvl_90, lvl_75, lvl_50 = lvls
    ax.contourf(
        XX, YY, ZZ,
        levels=[lvl_95, lvl_90, lvl_75, lvl_50, zmax * 1.05],
        colors=['#F2F4F7', '#E6EAEF', '#D8DEE6', '#C8D1DC'],
        alpha=0.92, zorder=1,
    )
    ax.contour(XX, YY, ZZ, levels=[lvl_75, lvl_50], colors=['#9FAAB6'], linewidths=0.6, alpha=0.55, zorder=2)
    ax.contour(XX, YY, ZZ, levels=[lvl_90], colors=['#6C7A89'], linewidths=1.15, linestyles='--', alpha=0.88, zorder=3)
    ax.axhline(0, color='#AEB6BF', lw=0.65, ls=':', zorder=2)
    ax.axvline(0, color='#AEB6BF', lw=0.65, ls=':', zorder=2)


def main():
    zh = np.load(SD_SCRATCH / 'healthy_hist163_z24_windows_sd.npz', allow_pickle=False)['z_hist_w'].astype(np.float64)
    iw = np.load(SD_SCRATCH / 'iowa_sitedeconf_inputs.npz', allow_pickle=False)
    sub_tbl = pd.read_csv(SD_ARCHIVE / 'pd_subtyping' / 'iowa_sitedeconf_pd_subtypes_subject_table.csv').set_index('id')

    ids = pd.Index(iw['ids'].astype(str))
    y = iw['labels'].astype(int)
    z24_p = iw['z24_parts'][:, 0, :].astype(np.float64)
    zw = iw['z24_windows'].astype(np.float64)
    grp_arr = np.array([-1 if y[i] == 0 else int(sub_tbl.loc[ids[i], 'subtype_sd_oof_consensus']) for i in range(len(ids))])

    # Unsupervised 2D PCA over all 24 DeNQR CBraMod normative dimensions (zero labels)
    pca = PCA(n_components=2, random_state=42).fit(z24_p)
    var1, var2 = 100.0 * pca.explained_variance_ratio_
    H_xy = pca.transform(zh.reshape(-1, 24))
    IW_w_xy = pca.transform(zw.reshape(-1, 24)).reshape(len(ids), 50, 2)
    IW_s_xy = IW_w_xy.mean(axis=1)  # subject-level 2s-mean centroids in 2D PCA space

    # Consistent sign orientation: PD S1 centroid in positive PC1 & positive PC2 quadrant
    if IW_s_xy[grp_arr == 1, 0].mean() < 0:
        H_xy[:, 0] *= -1
        IW_w_xy[:, :, 0] *= -1
        IW_s_xy[:, 0] *= -1
    if IW_s_xy[grp_arr == 1, 1].mean() < 0:
        H_xy[:, 1] *= -1
        IW_w_xy[:, :, 1] *= -1
        IW_s_xy[:, 1] *= -1

    xlim = (-7.8, 10.8)
    ylim = (-6.2, 6.8)
    gx = np.linspace(xlim[0], xlim[1], 220)
    gy = np.linspace(ylim[0], ylim[1], 220)
    XX, YY = np.meshgrid(gx, gy)
    grid_pts = np.vstack([XX.ravel(), YY.ravel()])

    kde_h = gaussian_kde(H_xy.T)
    ZZ_h = kde_h(grid_pts).reshape(XX.shape)
    lvls_h = kde_highest_density_levels(ZZ_h, probs=(0.50, 0.75, 0.90, 0.95))
    lvl_90_h = lvls_h[1]
    zmax_h = float(ZZ_h.max())

    groups = [
        dict(
            g=-1, letter='(a)', title='HC',
            c_dark='#2B5B84', c_mid='#5B84B1', c_light='#C2D3E5',
            ov_pos=(-1.8, -5.50),
        ),
        dict(
            g=0, letter='(b)', title='PD S0',
            c_dark='#8C6A2E', c_mid='#C09A58', c_light='#E6D7B8',
            ov_pos=(-5.0, 4.85),
        ),
        dict(
            g=1, letter='(c)', title='PD S1',
            c_dark='#8E3534', c_mid='#B85D5A', c_light='#E4C1BF',
            ov_pos=(6.5, 5.15),
        ),
    ]

    fig, axes = plt.subplots(1, 4, figsize=(13.6, 3.95), dpi=300, sharex=True, sharey=True, facecolor='white')
    plt.subplots_adjust(left=0.058, right=0.988, top=0.845, bottom=0.225, wspace=0.11)

    group_kdes = []
    for ax, gs_cfg in zip(axes[:3], groups):
        m = grp_arr == gs_cfg['g']
        w_pts = IW_w_xy[m].reshape(-1, 2)    # all 2s windows of this group
        s_pts = IW_s_xy[m]                    # all subject centroids of this group
        mean_xy = s_pts.mean(axis=0)
        frac_out90 = 100.0 * float((kde_h(w_pts.T) < lvl_90_h).mean())

        kde_g = gaussian_kde(w_pts.T)
        ZZ_g = kde_g(grid_pts).reshape(XX.shape)
        lvl_80_g, lvl_50_g = kde_highest_density_levels(ZZ_g, probs=(0.50, 0.80))
        zmax_g = float(ZZ_g.max())
        group_kdes.append((gs_cfg, ZZ_g, lvl_80_g, lvl_50_g, zmax_g, mean_xy, int(m.sum()), frac_out90))

        draw_healthy_bg(ax, XX, YY, ZZ_h, lvls_h, zmax_h)

        # Group 2s-window occupancy filled contours (80% outer + 50% core)
        ax.contourf(
            XX, YY, ZZ_g,
            levels=[lvl_80_g, lvl_50_g, zmax_g * 1.05],
            colors=[gs_cfg['c_light'], gs_cfg['c_mid']],
            alpha=0.36, zorder=4,
        )
        ax.contour(XX, YY, ZZ_g, levels=[lvl_80_g], colors=[gs_cfg['c_dark']], linewidths=1.1, alpha=0.75, zorder=5)
        ax.contour(XX, YY, ZZ_g, levels=[lvl_50_g], colors=[gs_cfg['c_dark']], linewidths=1.9, alpha=0.96, zorder=6)

        # ALL individual subject centroids in this group
        ax.scatter(
            s_pts[:, 0], s_pts[:, 1], s=22,
            facecolor=gs_cfg['c_mid'], edgecolor='white', linewidths=0.45, alpha=0.78, zorder=7,
        )

        # Group centroid shift arrow from healthy reference origin (0, 0)
        if np.hypot(mean_xy[0], mean_xy[1]) > 0.45:
            ax.annotate(
                '', xy=(mean_xy[0], mean_xy[1]), xytext=(0, 0),
                arrowprops=dict(arrowstyle='-|>', color=gs_cfg['c_dark'], lw=1.85, mutation_scale=12, shrinkA=0, shrinkB=4),
                zorder=9,
            )
        ax.scatter(
            [mean_xy[0]], [mean_xy[1]], s=64, marker='o',
            facecolors='white', edgecolors=gs_cfg['c_dark'], linewidths=2.0, zorder=10,
        )

        ax.set_title(gs_cfg['title'], fontsize=12.0, fontweight='bold', color=gs_cfg['c_dark'], pad=10)
        ax.text(-0.14 if gs_cfg['g'] == -1 else -0.06, 1.09, gs_cfg['letter'],
                transform=ax.transAxes, fontsize=12.8, fontweight='bold', va='bottom', ha='left', color='#1C2833')

    # =========================================================================
    # Panel (d): Full-Cohort Group Overlay (50% core + 80% outer + centroid shifts)
    # =========================================================================
    axD = axes[3]
    draw_healthy_bg(axD, XX, YY, ZZ_h, lvls_h, zmax_h)
    for gs_cfg, ZZ_g, lvl_80_g, lvl_50_g, zmax_g, mean_xy, n_g, _ in group_kdes:
        axD.contourf(
            XX, YY, ZZ_g,
            levels=[lvl_50_g, zmax_g * 1.05],
            colors=[gs_cfg['c_mid']], alpha=0.22, zorder=4,
        )
        axD.contour(XX, YY, ZZ_g, levels=[lvl_80_g], colors=[gs_cfg['c_dark']], linewidths=0.95, linestyles='--', alpha=0.55, zorder=5)
        axD.contour(XX, YY, ZZ_g, levels=[lvl_50_g], colors=[gs_cfg['c_dark']], linewidths=2.0, linestyles='-', alpha=0.96, zorder=6)
        if np.hypot(mean_xy[0], mean_xy[1]) > 0.45:
            axD.annotate(
                '', xy=(mean_xy[0], mean_xy[1]), xytext=(0, 0),
                arrowprops=dict(arrowstyle='-|>', color=gs_cfg['c_dark'], lw=1.9, mutation_scale=12, shrinkA=0, shrinkB=4),
                zorder=8,
            )
        axD.scatter(
            [mean_xy[0]], [mean_xy[1]], s=64, marker='o',
            facecolors='white', edgecolors=gs_cfg['c_dark'], linewidths=2.0, zorder=9,
        )
        ox, oy = gs_cfg['ov_pos']
        axD.text(ox, oy, gs_cfg['title'], fontsize=10.5, fontweight='bold', color=gs_cfg['c_dark'],
                 ha='center', va='center', zorder=10)

    axD.set_title('Group overlay', fontsize=12.0, fontweight='bold', color='#1C2833', pad=10)
    axD.text(-0.06, 1.09, '(d)', transform=axD.transAxes, fontsize=12.8, fontweight='bold', va='bottom', ha='left', color='#1C2833')

    # Clean axes & integer ticks across all 4 panels
    for idx, ax in enumerate(axes):
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ax.set_xticks([-5, 0, 5, 10])
        ax.set_yticks([-6, -3, 0, 3, 6])
        ax.set_xlabel(f'PC1 ({var1:.1f}%)', fontsize=10.8)
        if idx == 0:
            ax.set_ylabel(f'PC2 ({var2:.1f}%)', fontsize=10.8)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

    # Compact single-row bottom legend
    leg_handles = [
        Patch(facecolor='#DCE2EA', edgecolor='#6C7A89', ls='--', lw=1.1, label='Healthy 90% ref'),
        Patch(facecolor='#5B84B1', edgecolor='#2B5B84', alpha=0.45, lw=1.3, label='HC'),
        Patch(facecolor='#C09A58', edgecolor='#8C6A2E', alpha=0.45, lw=1.3, label='PD S0'),
        Patch(facecolor='#B85D5A', edgecolor='#8E3534', alpha=0.45, lw=1.3, label='PD S1'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor='#7F8C9A', markeredgecolor='white', markersize=6.2, label='Subject centroid'),
        Line2D([0], [0], color='#2C3E50', lw=1.8, marker='o', mfc='white', mec='#2C3E50', mew=1.8, ms=6.6, label='Group shift'),
    ]
    fig.legend(
        handles=leg_handles, loc='lower center', bbox_to_anchor=(0.52, 0.025),
        ncol=6, frameon=False, fontsize=10.2, handlelength=1.6, handletextpad=0.45, columnspacing=1.35,
    )

    stem = 'fig_window_trajectories_2d_v2'
    fig.savefig(OUT_DIR / f'{stem}.png', dpi=300, bbox_inches='tight', facecolor='white')
    fig.savefig(OUT_DIR / f'{stem}.pdf', bbox_inches='tight', facecolor='white')
    plt.close(fig)

    p_pc1_s01 = mannwhitneyu(IW_s_xy[grp_arr == 0, 0], IW_s_xy[grp_arr == 1, 0]).pvalue
    p_pc2_s01 = mannwhitneyu(IW_s_xy[grp_arr == 0, 1], IW_s_xy[grp_arr == 1, 1]).pvalue
    p_pc1_hs1 = mannwhitneyu(IW_s_xy[grp_arr == -1, 0], IW_s_xy[grp_arr == 1, 0]).pvalue
    print(f'Saved {OUT_DIR / (stem + ".png")} and .pdf')
    for gs_cfg, _, _, _, _, mean_xy, n_g, f90 in group_kdes:
        print(f"  {gs_cfg['title']:6s} (n={n_g:2d}): centroid=({mean_xy[0]:+.2f}, {mean_xy[1]:+.2f}), Out90={f90:.1f}%")
    print(f'  Stats: PC1 S0 vs S1 P={p_pc1_s01:.2e} | PC2 S0 vs S1 P={p_pc2_s01:.2e} | PC1 HC vs S1 P={p_pc1_hs1:.2e}')


if __name__ == '__main__':
    main()
