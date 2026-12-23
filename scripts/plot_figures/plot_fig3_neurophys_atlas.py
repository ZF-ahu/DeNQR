"""Generate Fig. 3: Neurophysiological deviation atlas and individual heterogeneity on Iowa (N = 138).

Outputs:
  fig3_neurophys_atlas.{png,pdf}
"""
from __future__ import annotations

import json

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
from scipy.stats import gaussian_kde, kurtosis, mannwhitneyu, t as student_t, wilcoxon

SD_DIR = resolve_path(_CFG['paths']['denqr_artifacts_dir'])
FIG_DIR = resolve_path(_CFG['paths']['figures_output_dir'])
FIG_DIR.mkdir(parents=True, exist_ok=True)

CH_ORDER = ['Fp1', 'Fp2', 'F7', 'F3', 'Fz', 'F4', 'F8', 'T7', 'C3', 'C4', 'T8', 'P7', 'P3', 'P4', 'P8', 'O1', 'O2']
REG_ORDER = ['Frontal', 'Central', 'Temporal', 'Parietal', 'Occipital']
REG_SHORT = ['Fr', 'Ce', 'Te', 'Pa', 'Oc']
BANDS = ['delta', 'theta', 'alpha', 'beta']

C_PRI = '#2B5B84'
C_S1 = '#B85D5A'
C_S1_DARK = '#8E3534'
C_DARK = '#1C2833'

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


def bh_fdr(p):
    p = np.asarray(p, dtype=np.float64)
    o = np.argsort(p)
    q = np.clip(np.minimum.accumulate((p[o] * len(p) / np.arange(1, len(p) + 1))[::-1])[::-1], 0.0, 1.0)
    out = np.empty_like(q)
    out[o] = q
    return out


def hc3_effect_ci(X: np.ndarray, Y: np.ndarray):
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
    q = bh_fdr(pval)
    return d_adj, ci_half, pval, q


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


def make_info():
    montage = mne.channels.make_standard_montage('standard_1020')
    info = mne.create_info(CH_ORDER, sfreq=200.0, ch_types='eeg')
    info.set_montage(montage)
    return info


def draw_half_violin_bur(ax, vals, pos, width, color, side='left'):
    kde = gaussian_kde(vals, bw_method=0.38)
    y_grid = np.linspace(max(0.0, vals.min() - 2.0), vals.max() + 3.0, 220)
    dens = kde(y_grid)
    dens = dens / dens.max() * width
    if side == 'left':
        ax.fill_betweenx(y_grid, pos - dens, pos, facecolor=color, alpha=0.28, edgecolor=color, lw=1.0, zorder=2)
    else:
        ax.fill_betweenx(y_grid, pos, pos + dens, facecolor=color, alpha=0.28, edgecolor=color, lw=1.0, zorder=2)


def main():
    set_ieee_rc()
    iw = np.load(resolve_path(_CFG['paths']['iowa_denqr_inputs_npz']), allow_pickle=False)
    y = iw['labels'].astype(int)
    demo = iw['demo'].astype(np.float64)
    raw128 = iw['raw128'][:, 0, :].astype(np.float64)
    z128 = iw['x128'][:, 0, 2:].astype(np.float64)
    feat128 = json.loads((SD_DIR / 'denqr_128d' / 'model.json').read_text(encoding='utf-8'))['features']

    X_des = np.column_stack([np.ones(len(y)), y, demo[:, 0], demo[:, 1]])
    d_c, _, _, q_c = hc3_effect_ci(X_des, z128)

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
    info = make_info()

    fig = plt.figure(figsize=(10.8, 6.00), dpi=300, facecolor='white')
    rng_a = np.random.default_rng(20261125)

    # Panel (a)
    axA1 = fig.add_axes([0.072, 0.810, 0.242, 0.125])
    axA2 = fig.add_axes([0.072, 0.555, 0.242, 0.145])

    axA1.set_xscale('function', functions=(np.log1p, np.expm1))
    axA1.axvline(0.0, color='#95A5A6', lw=0.85, ls=':', zorder=0)
    is_pow_128 = np.array([f.startswith('log10_uV2_') for f in feat128], dtype=bool)
    is_wpli_128 = ~is_pow_128
    for yp, vals_k in [(1.0, kurt_raw), (0.0, kurt_dev)]:
        axA1.boxplot(
            [vals_k], positions=[yp], orientation='horizontal', widths=0.46,
            patch_artist=True, showfliers=False, zorder=2,
            boxprops=dict(facecolor='#EEF1F4', edgecolor='#566573', lw=0.95, alpha=0.72),
            medianprops=dict(color='#111111', lw=1.7),
            whiskerprops=dict(color='#566573', lw=0.9),
            capprops=dict(color='#566573', lw=0.9),
        )
        jit_p = yp + rng_a.uniform(-0.15, 0.15, size=int(is_pow_128.sum()))
        jit_w = yp + rng_a.uniform(-0.15, 0.15, size=int(is_wpli_128.sum()))
        axA1.scatter(vals_k[is_pow_128], jit_p, s=13, color=C_PRI, edgecolors='white', lw=0.3, alpha=0.78, zorder=3)
        axA1.scatter(vals_k[is_wpli_128], jit_w, s=13, color=C_S1, edgecolors='white', lw=0.3, alpha=0.78, zorder=3.2)

    axA1.set_yticks([1.0, 0.0])
    axA1.set_yticklabels(['Raw', 'DeNQR'], fontsize=11.0)
    axA1.get_yticklabels()[1].set_fontweight('bold')
    axA1.get_yticklabels()[1].set_color(C_PRI)
    axA1.set_xlim(-0.02, 18.0)
    axA1.set_xticks([0, 0.5, 1, 2, 5, 10])
    axA1.set_xticklabels(['0', '0.5', '1', '2', '5', '10'], fontsize=10.6)
    axA1.set_ylim(-0.55, 1.55)
    axA1.set_xlabel('|Excess kurtosis|', fontsize=11.2, labelpad=2.5)
    axA1.set_title('Tail calibration', fontsize=11.6, fontweight='bold', pad=8, loc='left')
    leg_a1 = [
        Line2D([0], [0], marker='o', color='none', markerfacecolor=C_PRI, markeredgecolor='white',
               markeredgewidth=0.3, markersize=6.0, label='Power'),
        Line2D([0], [0], marker='o', color='none', markerfacecolor=C_S1, markeredgecolor='white',
               markeredgewidth=0.3, markersize=6.0, label='wPLI'),
    ]
    axA1.legend(
        handles=leg_a1, loc='lower right', bbox_to_anchor=(1.05, 1.03),
        ncol=2, frameon=False, fontsize=9.8, handletextpad=0.12, columnspacing=0.45,
    )
    axA1.text(0.99, 0.08, fmt_p_sci(p_kurt), transform=axA1.transAxes,
              ha='right', va='bottom', fontsize=10.4, fontweight='bold', color=C_DARK,
              bbox=dict(fc='white', ec='none', alpha=0.82, pad=0.8))
    axA1.spines['top'].set_visible(False)
    axA1.spines['right'].set_visible(False)
    axA1.grid(axis='x', ls='--', lw=0.5, alpha=0.30)

    axA2.axhline(0.0, color='#666666', lw=0.90, ls='--', zorder=1)
    x_g = np.arange(len(band_groups))
    for gi, (gname, gidx, gcol) in enumerate(band_groups):
        dg = delta_d[gidx]
        gmean = float(dg.mean())
        gsem = float(dg.std(ddof=1) / np.sqrt(len(dg)))
        gp = float(wilcoxon(abs_d_dev[gidx], abs_d_raw[gidx]).pvalue)
        gstar = '***' if gp < 1e-3 else ('**' if gp < 0.01 else ('*' if gp < 0.05 else ''))

        axA2.bar(gi, gmean, width=0.56, color=gcol, alpha=0.34, edgecolor=gcol, lw=1.0, zorder=2)
        jit_g = gi + rng_a.uniform(-0.18, 0.18, size=len(dg))
        axA2.scatter(jit_g, dg, s=13 if len(dg) < 30 else 9, color=gcol,
                     edgecolors='white', lw=0.25, alpha=0.78 if len(dg) < 30 else 0.56, zorder=3)
        axA2.errorbar(gi, gmean, yerr=1.96 * gsem, fmt='o', color=C_DARK,
                      markersize=3.8, elinewidth=1.2, capsize=2.8, capthick=1.0, zorder=5)
        if gstar:
            y_star = max(float(dg.max()), gmean + 1.96 * gsem) + 0.014
            axA2.text(gi, y_star, gstar, ha='center', va='bottom', fontsize=11.0, fontweight='bold', color=C_S1_DARK)

    axA2.set_xticks(x_g)
    axA2.set_xticklabels([g[0] for g in band_groups], fontsize=10.6)
    axA2.set_xlim(-0.58, len(band_groups) - 0.42)
    axA2.set_ylim(-0.125, 0.275)
    axA2.set_yticks([-0.1, 0.0, 0.1, 0.2])
    axA2.tick_params(axis='y', labelsize=10.6)
    axA2.set_ylabel(r'$\Delta |d|$', fontsize=11.4, fontweight='bold', labelpad=3)
    axA2.set_title('Effect-size gain', fontsize=12.0, fontweight='bold', pad=6, loc='left')
    axA2.text(0.99, 0.96, fmt_p_sci(p_delta_all), transform=axA2.transAxes,
              ha='right', va='top', fontsize=10.4, fontweight='bold', color=C_DARK)
    axA2.spines['top'].set_visible(False)
    axA2.spines['right'].set_visible(False)
    axA2.grid(axis='y', ls='--', lw=0.5, alpha=0.30)

    # Panel (b): 2x2 Scalp Topomaps
    band_titles = [('delta', 'Delta'), ('theta', 'Theta'), ('alpha', 'Alpha'), ('beta', 'Beta')]
    vlim = 1.08
    im_ref = None
    b_x = [0.354, 0.464]
    b_y = [0.768, 0.545]
    b_w, b_h = 0.102, 0.160
    for k, (bnd, btitle) in enumerate(band_titles):
        ax_t = fig.add_axes([b_x[k % 2], b_y[k // 2], b_w, b_h])
        vals = np.array([d_c[feat128.index(f'log10_uV2_{ch}_{bnd}')] for ch in CH_ORDER], dtype=np.float64)
        mask = np.array([q_c[feat128.index(f'log10_uV2_{ch}_{bnd}')] < 0.05 for ch in CH_ORDER], dtype=bool)
        im_ref, _ = mne.viz.plot_topomap(
            vals, info, axes=ax_t, show=False, cmap='RdBu_r', vlim=(-vlim, vlim),
            contours=4, extrapolate='head', sphere=(0.0, 0.0, 0.0, 0.095),
            mask=mask, mask_params=dict(marker='o', markerfacecolor='white', markeredgecolor='#111111', markersize=4.4, markeredgewidth=0.85),
        )
        ax_t.set_title(btitle, fontsize=11.6, fontweight='bold', pad=4.0)

    cax_b = fig.add_axes([0.576, 0.580, 0.011, 0.315])
    cbar_b = fig.colorbar(im_ref, cax=cax_b, ticks=[-1.0, -0.5, 0.0, 0.5, 1.0])
    cbar_b.set_label(r'$d_{\mathrm{adj}}$', fontsize=11.4, labelpad=3)
    cbar_b.ax.tick_params(labelsize=10.6)

    # Panel (c): 2x2 wPLI Matrices
    reg_idx = {r: i for i, r in enumerate([x.lower() for x in REG_ORDER])}
    c_x = [0.662, 0.798]
    c_y = [0.774, 0.558]
    c_w, c_h = 0.126, 0.156
    im_m = None
    for k, (bnd, btitle) in enumerate(band_titles):
        r_idx, c_idx = k // 2, k % 2
        ax_m = fig.add_axes([c_x[c_idx], c_y[r_idx], c_w, c_h])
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
                    ax_m.scatter([c_j], [r_i], s=34, facecolor='white', edgecolor='#111111', lw=0.95, zorder=4)
        ax_m.set_xticks(np.arange(5))
        ax_m.set_yticks(np.arange(5))
        if r_idx == 1:
            ax_m.set_xticklabels(REG_SHORT, fontsize=9.6, ha='center')
        else:
            ax_m.set_xticklabels([])
        if c_idx == 0:
            ax_m.set_yticklabels(REG_SHORT, fontsize=9.8)
        else:
            ax_m.set_yticklabels([])
        ax_m.tick_params(length=2.8, pad=2.2)
        ax_m.set_title(f'wPLI {btitle}', fontsize=11.4, fontweight='bold', pad=4.0)
        ax_m.spines['top'].set_visible(False)
        ax_m.spines['right'].set_visible(False)

    cax_c = fig.add_axes([0.936, 0.580, 0.011, 0.315])
    cbar_c = fig.colorbar(im_m, cax=cax_c, ticks=[-0.6, -0.3, 0.0, 0.3, 0.6])
    cbar_c.set_label(r'wPLI $d_{\mathrm{adj}}$', fontsize=11.4, labelpad=3)
    cbar_c.ax.tick_params(labelsize=10.6)

    # Panel (d)
    pow_idx = [[k for k, f in enumerate(feat128) if f.startswith('log10_uV2_') and f.endswith(f'_{bnd}')] for bnd in BANDS]
    con_idx = [[k for k, f in enumerate(feat128) if f.startswith(f'dbsq_wpli__{bnd}__')] for bnd in BANDS]
    dom_labels = [r'P-$\delta$', r'P-$\theta$', r'P-$\alpha$', r'P-$\beta$', r'C-$\delta$', r'C-$\theta$', r'C-$\alpha$', r'C-$\beta$']
    rng_d = np.random.default_rng(20261126)

    dom_mat = np.column_stack([z128[:, ix].mean(axis=1) for ix in (pow_idx + con_idx)])
    th_idx = [feat128.index(f'log10_uV2_{ch}_theta') for ch in CH_ORDER]
    ov_hc = 100.0 * (z128[hc_mask][:, th_idx] > 1.96).mean(axis=0)
    ov_pd = 100.0 * (z128[pd_mask][:, th_idx] > 1.96).mean(axis=0)

    prof_x = [0.072, 0.356]
    prof_w = 0.258
    im_ov_ref = None
    for col_i, (gtitle, gmask, gcol, ov_vals) in enumerate([
        ('HC', hc_mask, C_PRI, ov_hc),
        ('PD', pd_mask, C_S1, ov_pd),
    ]):
        ax_prof = fig.add_axes([prof_x[col_i], 0.245, prof_w, 0.160])
        ax_map = fig.add_axes([prof_x[col_i] + 0.062, 0.015, 0.132, 0.138])

        sub_dom = dom_mat[gmask]
        means = sub_dom.mean(axis=0)
        ci95 = 1.96 * sub_dom.std(axis=0, ddof=1) / np.sqrt(sub_dom.shape[0])

        ax_prof.axhspan(-1.96, 1.96, color='#EAECEE', alpha=0.68, zorder=0)
        ax_prof.axhline(0, color='#666666', ls='--', lw=0.85, zorder=1)
        ax_prof.axvline(3.5, color='#999999', ls=':', lw=0.90, zorder=1)
        ax_prof.bar(np.arange(8), means, width=0.56, color=gcol, alpha=0.28, edgecolor=gcol, lw=0.85, zorder=2)

        for di in range(8):
            jit = di + rng_d.uniform(-0.22, 0.22, size=sub_dom.shape[0])
            ax_prof.scatter(jit, sub_dom[:, di], s=9.0 if sub_dom.shape[0] > 60 else 11.0,
                            color=gcol, alpha=0.30 if sub_dom.shape[0] > 60 else 0.38, edgecolors='none', zorder=3)
        ax_prof.errorbar(
            np.arange(8), means, yerr=ci95,
            fmt='o', color=C_DARK, markerfacecolor=gcol, markeredgecolor='#111111',
            markeredgewidth=0.8, markersize=4.8, ecolor='#111111',
            elinewidth=1.2, capsize=2.5, capthick=1.0, zorder=5,
        )

        ax_prof.set_xticks(np.arange(8))
        ax_prof.set_xticklabels(dom_labels, fontsize=10.3)
        ax_prof.set_xlim(-0.62, 7.62)
        ax_prof.set_ylim(-3.4, 4.4)
        ax_prof.set_yticks([-2, 0, 2, 4])
        ax_prof.tick_params(axis='y', labelsize=10.8)
        if col_i == 0:
            ax_prof.set_ylabel('DeNQR $z$-score', fontsize=11.6, fontweight='bold', labelpad=3)
        else:
            ax_prof.set_yticklabels([])
        ax_prof.set_title(gtitle, fontsize=12.0, fontweight='bold', color=gcol, pad=5)
        ax_prof.spines['top'].set_visible(False)
        ax_prof.spines['right'].set_visible(False)

        im_ov_ref, _ = mne.viz.plot_topomap(
            ov_vals, info, axes=ax_map, show=False, cmap=OVERLAP_CMAP, vlim=(0.0, 52.0),
            contours=4, extrapolate='head', sphere=(0.0, 0.0, 0.0, 0.095),
            sensors=True,
        )
        ax_map.set_title(r'$\theta$ overlap ($z > 1.96$)', fontsize=11.0, fontweight='bold', pad=3.5)

    leg_d = [
        Line2D([0], [0], marker='o', color='none', markerfacecolor=C_PRI, alpha=0.48, markersize=6.0, label='Subjects'),
        Line2D([0], [0], marker='o', color='#111111', markerfacecolor=C_PRI, markeredgecolor='#111111',
               markersize=6.0, lw=1.2, label='Mean ± 95% CI'),
        Patch(facecolor='#EAECEE', edgecolor='none', label='±1.96 ref'),
    ]
    fig.legend(
        handles=leg_d, loc='lower center', bbox_to_anchor=(0.345, 0.440),
        ncol=3, frameon=False, fontsize=10.8, handlelength=1.2, columnspacing=1.1, handletextpad=0.35,
    )

    cax_ov = fig.add_axes([0.630, 0.022, 0.011, 0.132])
    cb_ov = fig.colorbar(im_ov_ref, cax=cax_ov, ticks=[0, 25, 50])
    cb_ov.set_label('% subjects', fontsize=10.8, labelpad=3)
    cb_ov.ax.tick_params(labelsize=10.4)

    # Individual deviation burden (right bottom)
    ax_bur = fig.add_axes([0.768, 0.055, 0.215, 0.355])
    burden = (z128 > 1.96).sum(axis=1)
    b_hc, b_pd = burden[hc_mask], burden[pd_mask]
    _, p_bur = mannwhitneyu(b_pd, b_hc, alternative='two-sided')

    for pos_b, vals_b, col_b in [(0.0, b_hc, C_PRI), (1.0, b_pd, C_S1)]:
        draw_half_violin_bur(ax_bur, vals_b, pos_b - 0.06, width=0.26, color=col_b, side='left')
        ax_bur.boxplot(
            [vals_b], positions=[pos_b], widths=0.14, patch_artist=True, showfliers=False, zorder=4,
            boxprops=dict(facecolor='white', edgecolor=col_b, lw=1.15),
            medianprops=dict(color='#111111', lw=1.9),
            whiskerprops=dict(color=col_b, lw=1.05),
            capprops=dict(color=col_b, lw=1.05),
        )
        jit_b = pos_b + 0.14 + rng_d.uniform(-0.06, 0.09, size=len(vals_b))
        ax_bur.scatter(jit_b, vals_b, s=14 if len(vals_b) < 60 else 11,
                       color=col_b, alpha=0.58, edgecolors='white', lw=0.25, zorder=3)
        ax_bur.text(
            pos_b - 0.115, float(np.median(vals_b)), f'{int(round(np.median(vals_b)))}',
            ha='right', va='center', fontsize=10.8, fontweight='bold', color='#1C2833', zorder=6,
        )

    y_brk = 66.5
    ax_bur.plot([0.0, 0.0, 1.0, 1.0], [y_brk - 2.0, y_brk, y_brk, y_brk - 2.0], color='#2C3E50', lw=1.05)
    ax_bur.text(0.5, y_brk + 1.6, fmt_p_sci(p_bur), ha='center', va='bottom', fontsize=10.8, fontweight='bold', color=C_DARK)

    ax_bur.set_xticks([0.0, 1.0])
    ax_bur.set_xticklabels(['HC', 'PD'], fontsize=11.4, fontweight='bold')
    ax_bur.set_xlim(-0.48, 1.44)
    ax_bur.set_ylim(-2.5, 78.0)
    ax_bur.set_yticks([0, 20, 40, 60])
    ax_bur.tick_params(axis='y', labelsize=10.8)
    ax_bur.set_ylabel(r'Extreme features ($z > 1.96$)', fontsize=11.6, fontweight='bold', labelpad=3)
    ax_bur.set_title('Individual deviation burden', fontsize=12.0, fontweight='bold', pad=6)
    ax_bur.spines['top'].set_visible(False)
    ax_bur.spines['right'].set_visible(False)
    ax_bur.grid(axis='y', ls='--', lw=0.5, alpha=0.30)

    fig.text(0.010, 0.968, '(a)', fontsize=13.8, fontweight='bold', va='top', ha='left')
    fig.text(0.332, 0.968, '(b)', fontsize=13.8, fontweight='bold', va='top', ha='left')
    fig.text(0.625, 0.968, '(c)', fontsize=13.8, fontweight='bold', va='top', ha='left')
    fig.text(0.010, 0.468, '(d)', fontsize=13.8, fontweight='bold', va='top', ha='left')

    stem = 'fig3_neurophys_atlas'
    fig.savefig(FIG_DIR / f'{stem}.png', dpi=300, bbox_inches='tight', pad_inches=0.06, facecolor='white')
    fig.savefig(FIG_DIR / f'{stem}.pdf', bbox_inches='tight', pad_inches=0.06, facecolor='white')
    plt.close(fig)
    print(f'Saved: {FIG_DIR / stem}.png')
    print(f'Saved: {FIG_DIR / stem}.pdf')


if __name__ == '__main__':
    main()
