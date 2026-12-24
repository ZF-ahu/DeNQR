"""Generate Fig. 5: Interpretability of 24D foundation model deviations and window-level MIL dynamics on Iowa (N = 138).

Outputs:
  fig5_interpretability.{png,pdf}
"""
from __future__ import annotations

import json

from denqr.config import load_config, resolve_path

_CFG = load_config()

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Circle
import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde, mannwhitneyu, pearsonr, t as student_t

SD_DIR = resolve_path(_CFG['paths']['denqr_artifacts_dir'])
PARTICIPANTS = resolve_path(_CFG['paths']['iowa_participants_tsv'])
OUT_DIR = resolve_path(_CFG['paths']['figures_output_dir'])
OUT_DIR.mkdir(parents=True, exist_ok=True)

BANDS = ['delta', 'theta', 'alpha', 'beta']
C_PRI = '#2B5B84'
C_S1 = '#B85D5A'
C_GOLD = '#C6923A'
C_GOLD_EDGE = '#7A5418'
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


def fmt_p_sci(p: float) -> str:
    if p < 1e-3:
        exp = int(np.floor(np.log10(p)))
        mant = p / (10.0 ** exp)
        return rf'$P = {mant:.1f}\times 10^{{{exp}}}$'
    return rf'$P = {p:.3f}$'


def draw_raincloud_c(ax, groups, colors, labels, rng, half_width=0.32):
    for idx, (vals, col) in enumerate(zip(groups, colors)):
        vals = np.asarray(vals, dtype=np.float64)
        kde = gaussian_kde(vals, bw_method='scott')
        lo, hi = np.percentile(vals, [1, 99])
        span = max(hi - lo, 1e-6)
        grid = np.linspace(vals.min() - 0.12 * span, vals.max() + 0.12 * span, 200)
        dens = kde(grid)
        dens = dens / dens.max() * half_width
        ax.fill_betweenx(grid, idx - 0.05 - dens, idx - 0.05, facecolor=col, alpha=0.30, edgecolor=col, lw=1.0, zorder=2)

        q1, med, q3 = np.percentile(vals, [25, 50, 75])
        iqr = q3 - q1
        w_lo = vals[vals >= q1 - 1.5 * iqr].min()
        w_hi = vals[vals <= q3 + 1.5 * iqr].max()
        bx_x = idx + 0.04
        bx_w = 0.12
        ax.plot([bx_x, bx_x], [w_lo, w_hi], color=C_DARK, lw=1.05, zorder=3)
        ax.add_patch(plt.Rectangle(
            (bx_x - bx_w / 2, q1), bx_w, q3 - q1,
            facecolor=col, edgecolor=C_DARK, lw=0.95, alpha=0.85, zorder=4,
        ))
        ax.plot([bx_x - bx_w / 2, bx_x + bx_w / 2], [med, med], color='white', lw=1.8, zorder=5)

        jit = rng.uniform(0.14, 0.25, size=len(vals))
        ax.scatter(idx + jit, vals, s=15, facecolor=col, edgecolor='white', linewidth=0.32, alpha=0.68, zorder=3)

    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, fontsize=11.4, fontweight='bold')
    ax.set_xlim(-0.50, len(labels) - 0.58)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.grid(axis='y', ls='--', lw=0.5, alpha=0.28)


def main():
    set_ieee_rc()
    iw = np.load(resolve_path(_CFG['paths']['iowa_denqr_inputs_npz']), allow_pickle=False)
    ids = pd.Index(iw['ids'].astype(str))
    y = iw['labels'].astype(np.float64)
    age = (iw['demo'][:, 0].astype(np.float64) - 65.0) / 10.0
    sex = iw['demo'][:, 1].astype(np.float64)
    X_des = np.column_stack([np.ones(len(y)), y, age, sex])

    raw24 = iw['raw24_parts'][:, 0, :].astype(np.float64)
    sd24 = iw['z24_parts'][:, 0, :].astype(np.float64)
    z128 = iw['x128'][:, 0, 2:].astype(np.float64)
    w24 = iw['z24_windows'].astype(np.float64)
    w24_std = w24.std(axis=1)

    feat128 = json.loads((SD_DIR / 'denqr_128d' / 'model.json').read_text(encoding='utf-8'))['features']
    part_df = pd.read_csv(PARTICIPANTS, sep='\t').set_index('participant_id')
    raw_pids = ids.astype(str).str.replace('^ds004584:', '', regex=True)
    moca_all = part_df.loc[raw_pids, 'MOCA'].to_numpy(dtype=np.float64)

    mil_cache = np.load(SD_DIR / 'iowa_denqr_mil_oof_attention.npz', allow_pickle=False)
    r_attn_norm = mil_cache['r_attn_norm'].astype(np.float64)
    mean_norm = np.linalg.norm(w24, axis=2).mean(axis=1)

    dr24, cir24, _, qr24 = hc3_effect_ci(X_des, raw24)
    dz24, ciz24, _, qz24 = hc3_effect_ci(X_des, sd24)
    sig_idx = np.flatnonzero(qz24 < 0.05)
    sig_idx = sig_idx[np.argsort(dz24[sig_idx])]
    sd_only_mask = (qr24[sig_idx] >= 0.05) & (qz24[sig_idx] < 0.05)

    dom_vecs = []
    for bnd in BANDS:
        pidx = [k for k, f in enumerate(feat128) if f.startswith('log10_uV2_') and f.endswith(f'_{bnd}')]
        dom_vecs.append(z128[:, pidx].mean(axis=1))
    for bnd in BANDS:
        cidx = [k for k, f in enumerate(feat128) if f.startswith(f'dbsq_wpli__{bnd}__')]
        dom_vecs.append(z128[:, cidx].mean(axis=1))
    dom_mat = np.column_stack(dom_vecs)

    latent_specs = [
        ('PC1', sd24[:, 0]),
        ('PC18', sd24[:, 17]),
        ('PC15', sd24[:, 14]),
        ('PC14', sd24[:, 13]),
        ('PC9', sd24[:, 8]),
        ('PC20', sd24[:, 19]),
        ('PC18 SD', w24_std[:, 17]),
    ]
    corr_mat = np.zeros((len(latent_specs), 9), dtype=np.float64)
    p_mat = np.ones_like(corr_mat)
    pd_m = (y == 1) & np.isfinite(moca_all)
    for ri, (_, vec) in enumerate(latent_specs):
        for cj in range(8):
            corr_mat[ri, cj], p_mat[ri, cj] = pearsonr(vec, dom_mat[:, cj])
        corr_mat[ri, 8], p_mat[ri, 8] = pearsonr(vec[pd_m], moca_all[pd_m])
    q_mat = bh_fdr(p_mat.ravel()).reshape(corr_mat.shape)

    fig = plt.figure(figsize=(10.8, 3.65), dpi=300, facecolor='white')
    axA = fig.add_axes([0.062, 0.175, 0.188, 0.685])
    axB = fig.add_axes([0.320, 0.165, 0.276, 0.630])
    caxB = fig.add_axes([0.604, 0.215, 0.012, 0.525])
    axC1 = fig.add_axes([0.742, 0.175, 0.094, 0.685])
    axC2 = fig.add_axes([0.900, 0.175, 0.094, 0.685])

    # Panel (a)
    y_pos = np.arange(len(sig_idx), dtype=np.float64)
    off = 0.17
    axA.axvline(0, color='#7F8C8D', ls='--', lw=0.95, zorder=1)
    for k, idx_pc in enumerate(sig_idx):
        axA.axhline(k, color='#ECF0F1', lw=0.80, zorder=0)
        is_new = bool(sd_only_mask[k])
        col_z = C_GOLD if is_new else C_PRI
        edge_z = C_GOLD_EDGE if is_new else 'white'
        axA.errorbar(dr24[idx_pc], k - off, xerr=cir24[idx_pc], fmt='o', ms=5.4, mfc='white', mec='#7F8C9A', mew=1.2,
                     ecolor='#B0BAC5', elinewidth=1.2, capsize=0, zorder=3)
        axA.errorbar(dz24[idx_pc], k + off, xerr=ciz24[idx_pc], fmt='o', ms=6.8, mfc=col_z, mec=edge_z, mew=0.9,
                     ecolor=col_z, elinewidth=1.7, capsize=0, zorder=4)

    axA.set_yticks(y_pos)
    axA.set_yticklabels([f'PC{i + 1}' for i in sig_idx], fontsize=11.0, fontweight='bold')
    for k, tick_lbl in enumerate(axA.get_yticklabels()):
        if sd_only_mask[k]:
            tick_lbl.set_color('#8C6018')
    axA.set_xlim(-1.18, 1.18)
    axA.set_xticks([-1.0, -0.5, 0.0, 0.5, 1.0])
    axA.tick_params(axis='x', labelsize=10.6)
    axA.set_ylim(-0.65, len(sig_idx) - 0.25)
    axA.set_xlabel(r'Effect size $d_{\mathrm{adj}}$ (PD $-$ HC)', fontsize=11.6, labelpad=4)
    axA.set_title('Latent effect sizes', fontsize=12.6, fontweight='bold', pad=11)
    axA.spines['top'].set_visible(False)
    axA.spines['right'].set_visible(False)

    leg_a = [
        Line2D([0], [0], marker='o', color='#B0BAC5', lw=1.2, mfc='white', mec='#7F8C9A', mew=1.2, ms=5.3, label='Raw'),
        Line2D([0], [0], marker='o', color=C_PRI, lw=1.6, mfc=C_PRI, mec='white', ms=6.2, label='DeNQR (FDR)'),
        Line2D([0], [0], marker='o', color=C_GOLD, lw=1.6, mfc=C_GOLD, mec=C_GOLD_EDGE, ms=6.2, label='DeNQR only'),
    ]
    axA.legend(handles=leg_a, loc='upper left', frameon=False, fontsize=9.6,
               handletextpad=0.28, labelspacing=0.26, borderaxespad=0.12, handlelength=1.15)

    # Panel (b): Balloon matrix
    cmap = plt.get_cmap('RdBu_r')
    norm = plt.Normalize(vmin=-0.85, vmax=0.85)
    n_rows, n_cols = corr_mat.shape
    axB.set_xlim(-0.58, n_cols - 0.42)
    axB.set_ylim(n_rows - 0.46, -0.54)
    axB.set_aspect('equal', adjustable='box')
    for r in range(n_rows):
        axB.axhline(r, color='#F0F3F5', lw=0.7, zorder=0)
    for c in range(n_cols):
        axB.axvline(c, color='#F0F3F5', lw=0.7, zorder=0)
    axB.axvline(3.5, color='#5D6D7E', lw=1.0, zorder=1)
    axB.axvline(7.5, color='#2C3E50', lw=1.15, ls='--', zorder=1)
    axB.axhline(5.5, color='#2C3E50', lw=1.0, ls='--', zorder=1)

    for ri in range(n_rows):
        for ci in range(n_cols):
            rv, qv = corr_mat[ri, ci], q_mat[ri, ci]
            is_sig = qv < 0.05
            if is_sig:
                rad = 0.405 + 0.065 * (min(abs(rv), 0.85) / 0.85)
            else:
                rad = 0.12 + 0.22 * (min(abs(rv), 0.85) / 0.85)
            rad = min(rad, 0.47)
            fc = cmap(norm(rv))
            ec = C_DARK if is_sig else '#CFD6DC'
            lw = 1.10 if is_sig else 0.55
            axB.add_patch(Circle((ci, ri), radius=rad, facecolor=fc, edgecolor=ec, linewidth=lw, zorder=3))
            if is_sig:
                tc = 'white' if abs(rv) >= 0.44 else C_DARK
                sign = '+' if rv > 0 else '-'
                txt = f'{sign}.{int(round(abs(rv) * 100)):02d}'
                axB.text(ci, ri, txt, ha='center', va='center', fontsize=7.8 if abs(rv) < 0.40 else 8.8,
                         fontweight='bold', color=tc, zorder=4)

    x_labels = [r'$\delta$', r'$\theta$', r'$\alpha$', r'$\beta$',
                r'$\delta$', r'$\theta$', r'$\alpha$', r'$\beta$', 'MoCA']
    axB.set_xticks(np.arange(n_cols))
    axB.set_xticklabels(x_labels, fontsize=11.0)
    axB.set_yticks(np.arange(n_rows))
    axB.set_yticklabels([x[0] for x in latent_specs], fontsize=11.0)
    axB.tick_params(length=3.0, pad=3.0)

    for x0, x1, grp_lbl in [(0, 3, 'Power'), (4, 7, 'wPLI')]:
        axB.plot([x0 - 0.35, x1 + 0.35], [-0.66, -0.66], color='#5D6D7E', lw=1.0, clip_on=False)
        axB.text((x0 + x1) / 2.0, -0.78, grp_lbl, ha='center', va='bottom', fontsize=11.0, fontweight='bold', color='#34495E')
    axB.text(8.0, -0.78, 'Cog.', ha='center', va='bottom', fontsize=11.0, fontweight='bold', color='#34495E')
    axB.spines['top'].set_visible(False)
    axB.spines['right'].set_visible(False)
    fig.text(0.458, 0.896, 'EEG and MoCA correlations', ha='center', va='bottom', fontsize=12.4, fontweight='bold')

    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cb = fig.colorbar(sm, cax=caxB, ticks=[-0.75, -0.5, -0.25, 0.0, 0.25, 0.5, 0.75])
    cb.set_label('Pearson $r$', fontsize=11.0, labelpad=3)
    cb.ax.tick_params(labelsize=10.4)

    # Panel (c)
    rng = np.random.default_rng(20261127)
    hc_norm, pd_norm = mean_norm[y == 0], mean_norm[y == 1]
    p_norm = float(mannwhitneyu(pd_norm, hc_norm).pvalue)
    draw_raincloud_c(axC1, [hc_norm, pd_norm], [C_PRI, C_S1], ['HC', 'PD'], rng)
    y_top1 = float(mean_norm.max()) + 0.62
    axC1.plot([0, 0, 1, 1], [y_top1 - 0.16, y_top1, y_top1, y_top1 - 0.16], color=C_DARK, lw=1.05)
    axC1.text(0.5, y_top1 + 0.10, fmt_p_sci(p_norm), ha='center', va='bottom', fontsize=10.4, fontweight='bold', color=C_DARK)
    axC1.set_ylim(float(mean_norm.min()) - 0.45, y_top1 + 0.85)
    axC1.tick_params(axis='y', labelsize=10.8)
    axC1.set_ylabel(r'Mean 2 s $\|z_t\|_2$', fontsize=11.4, labelpad=3)
    axC1.set_title('Dynamic deviation', fontsize=11.6, fontweight='bold', pad=11)

    hc_r, pd_r = r_attn_norm[y == 0], r_attn_norm[y == 1]
    p_r = float(mannwhitneyu(pd_r, hc_r).pvalue)
    axC2.axhline(0, color='#7F8C8D', ls=':', lw=0.95, zorder=1)
    draw_raincloud_c(axC2, [hc_r, pd_r], [C_PRI, C_S1], ['HC', 'PD'], rng)
    y_top2 = 0.80
    axC2.plot([0, 0, 1, 1], [y_top2 - 0.03, y_top2, y_top2, y_top2 - 0.03], color=C_DARK, lw=1.05)
    axC2.text(0.5, y_top2 + 0.03, fmt_p_sci(p_r), ha='center', va='bottom', fontsize=10.4, fontweight='bold', color=C_DARK)
    axC2.set_ylim(-0.58, 0.96)
    axC2.tick_params(axis='y', labelsize=10.8)
    axC2.set_ylabel(r'$r(\alpha_t, \|z_t\|_2)$', fontsize=11.4, labelpad=3)
    axC2.set_title('Attention correlation', fontsize=11.6, fontweight='bold', pad=11)

    for x_lbl, txt_lbl in [(0.008, '(a)'), (0.266, '(b)'), (0.684, '(c)')]:
        fig.text(x_lbl, 0.968, txt_lbl, fontsize=13.8, fontweight='bold', va='top', ha='left')

    stem = 'fig5_interpretability'
    fig.savefig(OUT_DIR / f'{stem}.png', dpi=300, bbox_inches='tight', pad_inches=0.06, facecolor='white')
    fig.savefig(OUT_DIR / f'{stem}.pdf', bbox_inches='tight', pad_inches=0.06, facecolor='white')
    plt.close(fig)
    print(f'Saved: {OUT_DIR / stem}.png')
    print(f'Saved: {OUT_DIR / stem}.pdf')


if __name__ == '__main__':
    main()
