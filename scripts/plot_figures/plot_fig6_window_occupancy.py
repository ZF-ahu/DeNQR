"""Generate Fig. 6: Full-cohort 2 s window occupancy in the 24D DeNQR latent space on Iowa (N = 138).

Outputs:
  fig6_window_occupancy.{png,pdf}
"""
from __future__ import annotations

from denqr.config import load_config, resolve_path

_CFG = load_config()

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde
from sklearn.decomposition import PCA

SD_SCRATCH = resolve_path(_CFG['paths']['denqr_artifacts_dir'])
SD_ARCHIVE = resolve_path(_CFG['paths']['results_dir'])
OUT_DIR = resolve_path(_CFG['paths']['figures_output_dir'])
OUT_DIR.mkdir(parents=True, exist_ok=True)

C_DARK = '#1C2833'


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


def kde_highest_density_levels(Z_grid: np.ndarray, probs=(0.50, 0.80)):
    flat = np.sort(Z_grid.ravel())[::-1]
    cdf = np.cumsum(flat)
    cdf /= cdf[-1]
    levels = []
    for p in probs:
        idx = np.searchsorted(cdf, p)
        levels.append(float(flat[min(idx, len(flat) - 1)]))
    return sorted(levels)


def draw_healthy_bg(ax, XX, YY, ZZ, lvls, zmax):
    lvl_95, lvl_90, lvl_75, lvl_50 = lvls
    ax.contourf(
        XX, YY, ZZ,
        levels=[lvl_95, lvl_90, lvl_75, lvl_50, zmax * 1.05],
        colors=['#F2F4F7', '#E6EAEF', '#D8DEE6', '#C8D1DC'],
        alpha=0.92, zorder=1,
    )
    ax.contour(XX, YY, ZZ, levels=[lvl_75, lvl_50], colors=['#9FAAB6'], linewidths=0.65, alpha=0.55, zorder=2)
    ax.contour(XX, YY, ZZ, levels=[lvl_90], colors=['#6C7A89'], linewidths=1.15, linestyles='--', alpha=0.88, zorder=3)
    ax.axhline(0, color='#AEB6BF', lw=0.70, ls=':', zorder=2)
    ax.axvline(0, color='#AEB6BF', lw=0.70, ls=':', zorder=2)


def main():
    set_ieee_rc()
    zh = np.load(SD_SCRATCH / 'healthy_test163_z24_windows.npz', allow_pickle=False)['z_hist_w'].astype(np.float64)
    iw = np.load(resolve_path(_CFG['paths']['iowa_denqr_inputs_npz']), allow_pickle=False)
    sub_tbl = pd.read_csv(SD_ARCHIVE / 'pd_subtyping' / 'iowa_denqr_pd_subtypes.csv').set_index('id')

    ids = pd.Index(iw['ids'].astype(str))
    y = iw['labels'].astype(int)
    z24_p = iw['z24_parts'][:, 0, :].astype(np.float64)
    zw = iw['z24_windows'].astype(np.float64)
    grp_arr = np.array([-1 if y[i] == 0 else int(sub_tbl.loc[ids[i], 'subtype_sd_oof_consensus']) for i in range(len(ids))])

    pca = PCA(n_components=2, random_state=42).fit(z24_p)
    var1, var2 = 100.0 * pca.explained_variance_ratio_
    H_xy = pca.transform(zh.reshape(-1, 24))
    IW_w_xy = pca.transform(zw.reshape(-1, 24)).reshape(len(ids), 50, 2)
    IW_s_xy = IW_w_xy.mean(axis=1)

    if IW_s_xy[grp_arr == 1, 0].mean() < 0:
        H_xy[:, 0] *= -1; IW_w_xy[:, :, 0] *= -1; IW_s_xy[:, 0] *= -1
    if IW_s_xy[grp_arr == 1, 1].mean() < 0:
        H_xy[:, 1] *= -1; IW_w_xy[:, :, 1] *= -1; IW_s_xy[:, 1] *= -1

    xlim = (-7.8, 10.8)
    ylim = (-6.5, 6.8)
    gx = np.linspace(xlim[0], xlim[1], 220)
    gy = np.linspace(ylim[0], ylim[1], 220)
    XX, YY = np.meshgrid(gx, gy)
    grid_pts = np.vstack([XX.ravel(), YY.ravel()])

    kde_h = gaussian_kde(H_xy.T)
    ZZ_h = kde_h(grid_pts).reshape(XX.shape)
    lvls_h = kde_highest_density_levels(ZZ_h, probs=(0.50, 0.75, 0.90, 0.95))
    zmax_h = float(ZZ_h.max())

    groups = [
        dict(g=-1, letter='(a)', title='HC',    c_dark='#2B5B84', c_mid='#5B84B1', c_light='#C2D3E5', ov_pos=(-2.8, -5.65)),
        dict(g=0,  letter='(b)', title='PD S0', c_dark='#8C6A2E', c_mid='#C09A58', c_light='#E6D7B8', ov_pos=(-5.0, 5.15)),
        dict(g=1,  letter='(c)', title='PD S1', c_dark='#8E3534', c_mid='#B85D5A', c_light='#E4C1BF', ov_pos=(6.4, 5.25)),
    ]

    fig, axes = plt.subplots(1, 4, figsize=(10.5, 3.12), dpi=300, sharex=True, sharey=True, facecolor='white')
    plt.subplots_adjust(left=0.072, right=0.990, top=0.840, bottom=0.265, wspace=0.10)

    group_kdes = []
    for ax, gs_cfg in zip(axes[:3], groups):
        m = grp_arr == gs_cfg['g']
        w_pts = IW_w_xy[m].reshape(-1, 2)
        s_pts = IW_s_xy[m]
        mean_xy = s_pts.mean(axis=0)
        kde_g = gaussian_kde(w_pts.T)
        ZZ_g = kde_g(grid_pts).reshape(XX.shape)
        lvl_80_g, lvl_50_g = kde_highest_density_levels(ZZ_g, probs=(0.50, 0.80))
        zmax_g = float(ZZ_g.max())
        group_kdes.append((gs_cfg, ZZ_g, lvl_80_g, lvl_50_g, zmax_g, mean_xy))

        draw_healthy_bg(ax, XX, YY, ZZ_h, lvls_h, zmax_h)
        ax.contourf(XX, YY, ZZ_g, levels=[lvl_80_g, lvl_50_g, zmax_g * 1.05],
                    colors=[gs_cfg['c_light'], gs_cfg['c_mid']], alpha=0.36, zorder=4)
        ax.contour(XX, YY, ZZ_g, levels=[lvl_80_g], colors=[gs_cfg['c_dark']], linewidths=1.1, alpha=0.75, zorder=5)
        ax.contour(XX, YY, ZZ_g, levels=[lvl_50_g], colors=[gs_cfg['c_dark']], linewidths=1.9, alpha=0.96, zorder=6)
        ax.scatter(s_pts[:, 0], s_pts[:, 1], s=20, facecolor=gs_cfg['c_mid'], edgecolor='white', linewidths=0.4, alpha=0.78, zorder=7)
        if np.hypot(mean_xy[0], mean_xy[1]) > 0.45:
            ax.annotate('', xy=(mean_xy[0], mean_xy[1]), xytext=(0, 0),
                        arrowprops=dict(arrowstyle='-|>', color=gs_cfg['c_dark'], lw=1.85, mutation_scale=12, shrinkA=0, shrinkB=4), zorder=9)
        ax.scatter([mean_xy[0]], [mean_xy[1]], s=58, marker='o', facecolors='white', edgecolors=gs_cfg['c_dark'], linewidths=1.9, zorder=10)
        ax.set_title(gs_cfg['title'], fontsize=12.6, fontweight='bold', color=gs_cfg['c_dark'], pad=8)
        ax.text(-0.15 if gs_cfg['g'] == -1 else -0.05, 1.08, gs_cfg['letter'],
                transform=ax.transAxes, fontsize=13.5, fontweight='bold', va='bottom', ha='left', color=C_DARK)

    axD = axes[3]
    draw_healthy_bg(axD, XX, YY, ZZ_h, lvls_h, zmax_h)
    for gs_cfg, ZZ_g, lvl_80_g, lvl_50_g, zmax_g, mean_xy in group_kdes:
        axD.contourf(XX, YY, ZZ_g, levels=[lvl_50_g, zmax_g * 1.05], colors=[gs_cfg['c_mid']], alpha=0.22, zorder=4)
        axD.contour(XX, YY, ZZ_g, levels=[lvl_80_g], colors=[gs_cfg['c_dark']], linewidths=0.95, linestyles='--', alpha=0.55, zorder=5)
        axD.contour(XX, YY, ZZ_g, levels=[lvl_50_g], colors=[gs_cfg['c_dark']], linewidths=2.0, linestyles='-', alpha=0.96, zorder=6)
        if np.hypot(mean_xy[0], mean_xy[1]) > 0.45:
            axD.annotate('', xy=(mean_xy[0], mean_xy[1]), xytext=(0, 0),
                         arrowprops=dict(arrowstyle='-|>', color=gs_cfg['c_dark'], lw=1.9, mutation_scale=12, shrinkA=0, shrinkB=4), zorder=8)
        axD.scatter([mean_xy[0]], [mean_xy[1]], s=58, marker='o', facecolors='white', edgecolors=gs_cfg['c_dark'], linewidths=1.9, zorder=9)
        ox, oy = gs_cfg['ov_pos']
        axD.text(ox, oy, gs_cfg['title'], fontsize=11.0, fontweight='bold', color=gs_cfg['c_dark'],
                 ha='center', va='center', bbox=dict(fc='white', ec='none', alpha=0.75, pad=0.6), zorder=10)
    axD.set_title('Group overlay', fontsize=12.6, fontweight='bold', color=C_DARK, pad=8)
    axD.text(-0.05, 1.08, '(d)', transform=axD.transAxes, fontsize=13.5, fontweight='bold', va='bottom', ha='left', color=C_DARK)

    for idx, ax in enumerate(axes):
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ax.set_xticks([-5, 0, 5, 10])
        ax.set_yticks([-6, -3, 0, 3, 6])
        ax.tick_params(labelsize=11.2)
        if idx == 0:
            ax.set_ylabel(f'PC2 ({var2:.1f}%)', fontsize=12.0, labelpad=4)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

    fig.text(0.531, 0.135, f'PC1 ({var1:.1f}%)', ha='center', va='center', fontsize=12.0)

    leg_handles = [
        Patch(facecolor='#DCE2EA', edgecolor='#6C7A89', ls='--', lw=1.1, label='Healthy 90% ref'),
        Patch(facecolor='#5B84B1', edgecolor='#2B5B84', alpha=0.45, lw=1.3, label='HC'),
        Patch(facecolor='#C09A58', edgecolor='#8C6A2E', alpha=0.45, lw=1.3, label='PD S0'),
        Patch(facecolor='#B85D5A', edgecolor='#8E3534', alpha=0.45, lw=1.3, label='PD S1'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor='#7F8C9A', markeredgecolor='white', markersize=6.6, label='Subject centroid'),
        Line2D([0], [0], color='#2C3E50', lw=1.8, marker='o', mfc='white', mec='#2C3E50', mew=1.8, ms=6.6, label='Group shift'),
    ]
    fig.legend(
        handles=leg_handles, loc='lower center', bbox_to_anchor=(0.525, 0.005),
        ncol=6, frameon=False, fontsize=11.0, handlelength=1.45, handletextpad=0.4, columnspacing=1.1,
    )

    stem = 'fig6_window_occupancy'
    fig.savefig(OUT_DIR / f'{stem}.png', dpi=300, bbox_inches='tight', pad_inches=0.06, facecolor='white')
    fig.savefig(OUT_DIR / f'{stem}.pdf', bbox_inches='tight', pad_inches=0.06, facecolor='white')
    plt.close(fig)
    print(f'Saved: {OUT_DIR / stem}.png')
    print(f'Saved: {OUT_DIR / stem}.pdf')


if __name__ == '__main__':
    main()
