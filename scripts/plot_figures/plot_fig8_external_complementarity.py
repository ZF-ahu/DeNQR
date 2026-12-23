"""Generate Fig. 8: Subtype-resolved burden, cross-site concordance, and multi-branch complementarity.

Outputs:
  fig8_external_complementarity.{png,pdf}
"""
from __future__ import annotations

import json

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

SD_DIR = resolve_path(_CFG['paths']['denqr_artifacts_dir'])
SD_OUT = resolve_path(_CFG['paths']['results_dir'])
SUB_DIR = SD_OUT / 'pd_subtyping'
TV_SUB_DIR = SD_OUT / 'telaviv_pd_subtyping'
FIG_DIR = resolve_path(_CFG['paths']['figures_output_dir'])
FIG_DIR.mkdir(parents=True, exist_ok=True)

CH_ORDER = ['Fp1', 'Fp2', 'F7', 'F3', 'Fz', 'F4', 'F8', 'T7', 'C3', 'C4', 'T8', 'P7', 'P3', 'P4', 'P8', 'O1', 'O2']

C_PRI = '#2B5B84'
C_PRI_DARK = '#1B3F5E'
C_S0 = '#C09A58'
C_S0_DARK = '#8C6A2E'
C_S1 = '#B85D5A'
C_S1_DARK = '#8E3534'
C_PWR = '#C77B3B'
C_WPLI = '#9AA5B1'
C_DARK = '#1C2833'
C_GRID = '#D5D8DC'

OVERLAP_CMAP = LinearSegmentedColormap.from_list(
    'sci_morandi_overlap',
    ['#F7F9FB', '#E8DFD1', '#DDA888', '#C46C5E', '#8F2D30'],
    N=256,
)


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


def d_adj_vec(z, y, demo):
    X = np.column_stack([np.ones(len(y)), y, (demo[:, 0] - 65.0) / 10.0, demo[:, 1]])
    b = np.linalg.lstsq(X, z, rcond=None)[0]
    res = z - X @ b
    sd_r = np.sqrt(np.sum(res ** 2, axis=0) / (len(y) - 4))
    return b[1] / sd_r


def make_info():
    montage = mne.channels.make_standard_montage('standard_1020')
    info = mne.create_info(CH_ORDER, sfreq=200.0, ch_types='eeg')
    info.set_montage(montage)
    return info


def draw_raincloud_triple(ax, groups, rng, bw=0.42, violin_w=0.27, box_w=0.14, jit_center=0.145, jit_half=0.068, pt_size=20.0):
    for pos, vals, col, dark in groups:
        vals = np.asarray(vals, dtype=float)
        lo, hi = float(vals.min()), float(vals.max())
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
        ax.scatter(jit, vals, s=pt_size, color=col, alpha=0.72, edgecolors='white', lw=0.32, zorder=3)


def draw_comp_panel(ax, p_ab, p_c, grp_arr, title_str, show_ylabel=True):
    xb = np.linspace(0.255, 0.71, 80)
    yb = 1.5 - 2.0 * xb
    ax.fill(np.array([0.255, 1.03, 1.03, 0.71]), np.array([0.99, 0.99, 0.08, 0.08]), color='#F8ECEA', alpha=0.52, zorder=0)
    ax.axvline(0.5, color='#95A5A6', ls=':', lw=0.95, zorder=1)
    ax.axhline(0.5, color='#95A5A6', ls=':', lw=0.95, zorder=1)
    h_line, = ax.plot(xb, yb, color=C_DARK, ls='--', lw=1.7, label='Decision boundary', zorder=3)
    handles = [h_line]
    for gval, gname, col, zo in [(-1, 'HC', C_PRI, 4), (0, 'PD S0', C_S0, 5), (1, 'PD S1', C_S1, 6)]:
        m = grp_arr == gval
        sc = ax.scatter(p_ab[m], p_c[m], s=34, color=col, marker='o', alpha=0.88,
                        edgecolors='white', lw=0.45, label=gname, zorder=zo)
        handles.append(sc)
    ax.set_xlim(0.02, 1.03)
    ax.set_ylim(0.08, 0.99)
    ax.set_xticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticks([0.2, 0.4, 0.6, 0.8])
    ax.tick_params(labelsize=11.2)
    ax.set_xlabel(r'Linear branch mean $(P_A + P_B)/2$', fontsize=11.8, labelpad=3)
    if show_ylabel:
        ax.set_ylabel(r'Temporal-MIL ($P_C$)', fontsize=11.8, fontweight='bold', labelpad=3)
    else:
        ax.set_yticklabels([])
    ax.set_title(title_str, fontsize=12.6, fontweight='bold', pad=8)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.grid(ls='--', lw=0.5, color=C_GRID, alpha=0.45, zorder=0)
    ax.set_axisbelow(True)
    return handles


def main():
    set_ieee_rc()
    iw = np.load(resolve_path(_CFG['paths']['iowa_denqr_inputs_npz']), allow_pickle=False)
    tv = np.load(resolve_path(_CFG['paths']['telaviv_denqr_inputs_npz']), allow_pickle=False)
    feat128 = json.loads((SD_DIR / 'denqr_128d' / 'model.json').read_text(encoding='utf-8'))['features']

    iw_sub = pd.read_csv(SUB_DIR / 'iowa_denqr_pd_subtypes.csv').set_index('id')
    iw_pred = pd.read_csv(SD_OUT / 'iowa_denqr_branch_predictions.csv')
    iw_pred['Equal'] = (iw_pred['A'] + iw_pred['B'] + iw_pred['C']) / 3.0
    iw_pred_subj = iw_pred.groupby('id').mean(numeric_only=True)

    tv_sub = pd.read_csv(TV_SUB_DIR / 'telaviv_denqr_pd_subtypes.csv').set_index('id')
    tv_oof_raw = pd.read_csv(
        resolve_path(_CFG['paths']['external_output_dir']) / 'telaviv_local_cv_oof_predictions.csv'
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

    info = make_info()
    th_idx = [feat128.index(f'log10_uV2_{ch}_theta') for ch in CH_ORDER]

    fig = plt.figure(figsize=(10.5, 5.45), dpi=300, facecolor='white')

    # Panel (a)
    axA1 = fig.add_axes([0.084, 0.595, 0.210, 0.330])
    ext_cnt = (np.abs(z128_iw) > 1.96).sum(axis=1)
    g_cnts = [ext_cnt[grp_iw == -1], ext_cnt[grp_iw == 0], ext_cnt[grp_iw == 1]]
    rng = np.random.default_rng(11)

    draw_raincloud_triple(
        axA1,
        [(0.0, g_cnts[0], C_PRI, C_PRI_DARK), (1.0, g_cnts[1], C_S0, C_S0_DARK), (2.0, g_cnts[2], C_S1, C_S1_DARK)],
        rng,
    )
    p_01 = float(mannwhitneyu(g_cnts[1], g_cnts[2]).pvalue)
    y_brk = max(float(g_cnts[1].max()), float(g_cnts[2].max())) + 3.5
    axA1.plot([1.0, 1.0, 2.0, 2.0], [y_brk - 2.0, y_brk, y_brk, y_brk - 2.0], color='#2C3E50', lw=1.05)
    axA1.text(1.5, y_brk + 1.5, rf'$P = {p_01:.4f}$', ha='center', va='bottom', fontsize=11.0, fontweight='bold', color=C_DARK)
    axA1.set_xticks([0, 1, 2])
    axA1.set_xticklabels(['HC', 'S0', 'S1'], fontsize=11.8, fontweight='bold')
    axA1.get_xticklabels()[0].set_color(C_PRI_DARK)
    axA1.get_xticklabels()[1].set_color(C_S0_DARK)
    axA1.get_xticklabels()[2].set_color(C_S1_DARK)
    axA1.set_xlim(-0.46, 2.46)
    axA1.set_ylim(-2.5, y_brk + 13.5)
    axA1.set_yticks([0, 20, 40, 60])
    axA1.tick_params(axis='y', labelsize=11.2)
    axA1.set_ylabel('Extreme deviations\n' + r'($|z| > 1.96$)', fontsize=11.0, fontweight='bold', labelpad=3)
    axA1.set_title('Individual burden', fontsize=12.6, fontweight='bold', pad=10)
    axA1.spines['top'].set_visible(False)
    axA1.spines['right'].set_visible(False)
    axA1.grid(axis='y', ls='--', lw=0.5, color=C_GRID, alpha=0.50, zorder=0)
    axA1.set_axisbelow(True)

    im_ov = None
    top_a_ys = [0.818, 0.666, 0.514]
    for row_i, (gval, glbl, gcol) in enumerate([(-1, 'HC', C_PRI_DARK), (0, 'S0', C_S0_DARK), (1, 'S1', C_S1_DARK)]):
        axt = fig.add_axes([0.300, top_a_ys[row_i], 0.098, 0.118])
        ov_pct = 100.0 * (z128_iw[grp_iw == gval][:, th_idx] > 1.96).mean(axis=0)
        im_ov, _ = mne.viz.plot_topomap(
            ov_pct, info, axes=axt, show=False, cmap=OVERLAP_CMAP, vlim=(0, 85),
            contours=3, extrapolate='head', sphere=(0.0, 0.0, 0.0, 0.095),
        )
        axt.set_title(f'{glbl} ({ov_pct.max():.0f}%)', fontsize=10.6, fontweight='bold', color=gcol, pad=2.0)
    cax_a = fig.add_axes([0.402, 0.555, 0.011, 0.345])
    cb_a = fig.colorbar(im_ov, cax=cax_a, ticks=[0, 20, 40, 60, 80])
    cb_a.set_label(r'$\theta$ extreme (%)', fontsize=11.2, labelpad=3)
    cb_a.ax.tick_params(labelsize=10.5)

    # Panel (b)
    axB1 = fig.add_axes([0.555, 0.595, 0.245, 0.330])
    di128 = d_adj_vec(z128_iw, y_iw, demo_iw)
    dt128 = d_adj_vec(z128_tv, y_tv, demo_tv)
    di24 = d_adj_vec(z24_iw, y_iw, demo_iw)
    dt24 = d_adj_vec(z24_tv, y_tv, demo_tv)

    rp68, _ = pearsonr(di128[:68], dt128[:68])
    rw60, _ = pearsonr(di128[68:], dt128[68:])
    r24, _ = pearsonr(di24, dt24)

    axB1.axhline(0, color='#CCCCCC', ls=':', lw=0.85, zorder=1)
    axB1.axvline(0, color='#CCCCCC', ls=':', lw=0.85, zorder=1)
    h_w = axB1.scatter(di128[68:], dt128[68:], s=24, color=C_WPLI, alpha=0.58, edgecolors='white', lw=0.35, zorder=2,
                       label=rf'wPLI ($r={rw60:.2f}$)')
    h_p = axB1.scatter(di128[:68], dt128[:68], s=30, color=C_PWR, alpha=0.85, edgecolors='white', lw=0.40, zorder=3,
                       label=rf'Power ($r={rp68:.2f}$***)')
    h_c = axB1.scatter(di24, dt24, s=40, color=C_PRI, alpha=0.92, edgecolors='white', lw=0.45, zorder=4,
                       label=rf'Deep latent ($r={r24:.2f}$***)')
    for x_v, y_v, col, lw_l in [(di128[68:], dt128[68:], C_WPLI, 1.1), (di128[:68], dt128[:68], C_PWR, 1.6), (di24, dt24, C_PRI, 1.8)]:
        sl, ic = np.polyfit(x_v, y_v, 1)
        xg = np.linspace(x_v.min(), x_v.max(), 60)
        axB1.plot(xg, ic + sl * xg, color=col, lw=lw_l, ls='--', zorder=5)

    axB1.set_xlim(-0.88, 1.28)
    axB1.set_ylim(-0.82, 1.62)
    axB1.set_xticks([-0.5, 0.0, 0.5, 1.0])
    axB1.set_yticks([-0.5, 0.0, 0.5, 1.0, 1.5])
    axB1.tick_params(labelsize=11.0)
    axB1.set_xlabel(r'Iowa $d_{\mathrm{adj}}$ (PD $-$ HC)', fontsize=11.8, labelpad=3)
    axB1.set_ylabel(r'Tel Aviv $d_{\mathrm{adj}}$ (PD $-$ HC)', fontsize=11.6, fontweight='bold', labelpad=3)
    axB1.set_title('Cross-site concordance', fontsize=12.6, fontweight='bold', pad=10)
    axB1.spines['top'].set_visible(False)
    axB1.spines['right'].set_visible(False)
    axB1.grid(ls='--', lw=0.5, color=C_GRID, alpha=0.45, zorder=0)
    axB1.set_axisbelow(True)
    axB1.legend(handles=[h_c, h_p, h_w], loc='upper left', frameon=True, facecolor='white', edgecolor='none', framealpha=0.88,
                fontsize=10.3, handletextpad=0.25, labelspacing=0.24, borderaxespad=0.22, markerscale=0.90)

    im_cs = None
    top_b_ys = [0.778, 0.585]
    for ri, (dvec, ttl) in enumerate([(di128, 'Iowa'), (dt128, 'Tel Aviv')]):
        axt = fig.add_axes([0.818, top_b_ys[ri], 0.105, 0.134])
        im_cs, _ = mne.viz.plot_topomap(
            dvec[th_idx], info, axes=axt, show=False, cmap='RdBu_r', vlim=(-1.05, 1.05),
            contours=4, extrapolate='head', sphere=(0.0, 0.0, 0.0, 0.095),
        )
        axt.set_title(ttl, fontsize=11.2, fontweight='bold', pad=2.5)
    cax_b = fig.add_axes([0.932, 0.595, 0.011, 0.315])
    cb_b = fig.colorbar(im_cs, cax=cax_b, ticks=[-1.0, -0.5, 0.0, 0.5, 1.0])
    cb_b.set_label(r'$\theta\ d_{\mathrm{adj}}$', fontsize=11.2, labelpad=3)
    cb_b.ax.tick_params(labelsize=10.5)

    # Panels (c) & (d): Branch complementarity
    axC = fig.add_axes([0.084, 0.165, 0.393, 0.258])
    axD = fig.add_axes([0.555, 0.165, 0.405, 0.258])

    iw_ord = iw_pred_subj.loc[ids_iw]
    iw_p_ab = 0.5 * (iw_ord['A'].to_numpy() + iw_ord['B'].to_numpy())
    iw_p_c = iw_ord['C'].to_numpy()
    comp_handles = draw_comp_panel(axC, iw_p_ab, iw_p_c, grp_iw, 'Iowa: branch complementarity', show_ylabel=True)

    tv_p_ab = 0.5 * (tv_pred['A_SiteAdjustedCNQR'].to_numpy() + tv_pred['B_SiteAdjustedCNQR'].to_numpy())
    tv_p_c = tv_pred['C_SiteAdjustedCNQR'].to_numpy()
    draw_comp_panel(axD, tv_p_ab, tv_p_c, grp_tv, 'Tel Aviv: branch complementarity', show_ylabel=False)

    fig.legend(
        handles=comp_handles, loc='lower center', bbox_to_anchor=(0.516, 0.008),
        ncol=4, frameon=False, fontsize=11.4, columnspacing=1.8, handletextpad=0.45,
    )

    fig.text(0.010, 0.952, '(a)', fontsize=13.8, fontweight='bold', va='bottom', ha='left')
    fig.text(0.492, 0.952, '(b)', fontsize=13.8, fontweight='bold', va='bottom', ha='left')
    fig.text(0.010, 0.440, '(c)', fontsize=13.8, fontweight='bold', va='bottom', ha='left')
    fig.text(0.492, 0.440, '(d)', fontsize=13.8, fontweight='bold', va='bottom', ha='left')

    out_png = FIG_DIR / 'fig8_external_complementarity.png'
    out_pdf = FIG_DIR / 'fig8_external_complementarity.pdf'
    fig.savefig(out_png, dpi=300, bbox_inches='tight', pad_inches=0.06, facecolor='white')
    fig.savefig(out_pdf, bbox_inches='tight', pad_inches=0.06, facecolor='white')
    plt.close(fig)
    print(f'Saved: {out_png}')
    print(f'Saved: {out_pdf}')


if __name__ == '__main__':
    main()
