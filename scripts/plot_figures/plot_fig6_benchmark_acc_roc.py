"""Generate IEEE TNSRE-compliant Benchmark Comparison Figure v2:
  fig_benchmark_acc_roc_v2.{png,pdf}

DOES NOT overwrite the original fig_benchmark_acc_roc.{png,pdf}.
Upgrades vs v1:
  - Model name unified as DeNQR (replacing Ours).
  - Parenthesized panel labels (a) and (b), top-aligned.
  - Short 2-word panel titles: 'Diagnostic accuracy' and 'ROC curves'.
  - Removed the 2-line gray statistical method box in Panel (a) (moved to Caption);
    tightened x-axis right limit so bars & text scale crisply at 18.2 cm IEEE two-column print width.
  - Panel (b): simplified axis labels ('False positive rate', 'True positive rate') while keeping
    'Model (AUROC +/- SD)' legend with larger print-ready typography.
"""
from pathlib import Path

from denqr.config import load_config, resolve_path

_CFG = load_config()

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, roc_auc_score, roc_curve

BASE = resolve_path(_CFG['paths']['benchmarks_dir'])
SD_OUT = BASE / 'sitedeconf_cnqr'
OUT_DIR = SD_OUT / 'sci_figures'
OUT_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial', 'DejaVu Sans'],
    'font.size': 11.0,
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

MODELS = [
    ('SiteDeconf_Equal', 'DeNQR',          'Normative'),
    ('sa_cfm_flow_eq3',  'SA-CFM',         'Normative'),
    ('cvae_dual',        'CVAE',           'Normative'),
    ('gamlss_dual',      'GAMLSS',         'Normative'),
    ('cbramod_mil',      'CBraMod',        'Deep / FM'),
    ('eegconformer',     'EEGConformer',   'Deep / FM'),
    ('labram_mil',       'LaBraM',         'Deep / FM'),
    ('shallowconvnet',   'ShallowConvNet', 'Deep / FM'),
    ('medformer',        'Medformer',      'Deep / FM'),
    ('eegnet',           'EEGNet',         'Deep / FM'),
]


def load_all_oof():
    sd = pd.read_csv(SD_OUT / 'iowa_sitedeconf_branch_predictions.csv', float_precision='round_trip')
    s1 = pd.read_csv(BASE / 'suite1_normative_engines' / 'suite1_outer_predictions.csv', float_precision='round_trip')
    s2 = pd.read_csv(BASE / 'suite2_dl_and_foundation' / 'suite2_s10_outer_predictions.csv', float_precision='round_trip')
    sa = pd.read_csv(SD_OUT / 'sa_cfm_benchmark' / 'sa_cfm_iowa_outer_predictions.csv', float_precision='round_trip')

    ours = sd[['seed', 'fold', 'id', 'label']].copy()
    ours['input'] = 'SiteDeconf_Equal'
    ours['score'] = (sd['A'] + sd['B'] + sd['C']) / 3.0
    ours['prediction'] = (ours['score'] > 0.5).astype(int)

    keep_keys = [m[0] for m in MODELS]
    df = pd.concat([
        ours,
        sa[sa['input'].isin(keep_keys)],
        s1[s1['input'].isin(keep_keys)],
        s2[s2['input'].isin(keep_keys)],
    ], ignore_index=True)

    piv_p = df.pivot(index=['seed', 'fold', 'id', 'label'], columns='input', values='prediction')
    piv_s = df.pivot(index=['seed', 'fold', 'id', 'label'], columns='input', values='score')
    assert piv_p.shape == (1380, len(MODELS))
    return piv_p, piv_s


def bh_fdr(pvals):
    pv = np.asarray(pvals, dtype=np.float64)
    m = len(pv)
    order = np.argsort(pv)
    ranked = pv[order] * m / np.arange(1, m + 1, dtype=np.float64)
    q_sorted = np.clip(np.minimum.accumulate(ranked[::-1])[::-1], 0.0, 1.0)
    q = np.empty_like(q_sorted)
    q[order] = q_sorted
    return q


def paired_sign_flip_perm(diff_vec, n_perm=50000, seed=20261124):
    d = np.asarray(diff_vec, dtype=np.float64)
    obs = abs(float(d.mean()))
    if obs == 0.0:
        return 1.0
    rng = np.random.default_rng(seed)
    ge = 0
    for start in range(0, n_perm, 5000):
        b = min(5000, n_perm - start)
        signs = rng.choice((-1.0, 1.0), size=(b, len(d)))
        ge += int(np.sum(np.abs(signs @ d) / len(d) >= obs - 1e-12))
    return float((1 + ge) / (n_perm + 1))


def p_to_stars(p: float) -> str:
    if p < 0.001:
        return '***'
    if p < 0.01:
        return '**'
    if p < 0.05:
        return '*'
    return 'ns'


def main():
    piv_p, piv_s = load_all_oof()
    y_all = piv_p.index.get_level_values('label').to_numpy().astype(int)
    seeds_all = piv_p.index.get_level_values('seed').to_numpy().astype(int)
    ids_all = piv_p.index.get_level_values('id').to_numpy()
    uniq_seeds = np.sort(np.unique(seeds_all))
    uniq_ids = np.unique(ids_all)

    fpr_grid = np.linspace(0.0, 1.0, 201)
    stats = {}
    for key, label, tier in MODELS:
        pr = piv_p[key].to_numpy().astype(int)
        sc = piv_s[key].to_numpy().astype(float)
        ok = (pr == y_all).astype(np.float64)

        accs, aucs, tprs = [], [], []
        for s in uniq_seeds:
            m = (seeds_all == s)
            accs.append(accuracy_score(y_all[m], pr[m]))
            aucs.append(roc_auc_score(y_all[m], sc[m]))
            fpr, tpr, _ = roc_curve(y_all[m], sc[m])
            t_interp = np.interp(fpr_grid, fpr, tpr)
            t_interp[0] = 0.0
            tprs.append(t_interp)

        subj_acc = np.array([ok[ids_all == sid].mean() for sid in uniq_ids], dtype=np.float64)
        stats[key] = dict(
            key=key, label=label, tier=tier,
            accs=np.asarray(accs), acc_mean=float(np.mean(accs)), acc_sd=float(np.std(accs, ddof=1)),
            aucs=np.asarray(aucs), auc_mean=float(np.mean(aucs)), auc_sd=float(np.std(aucs, ddof=1)),
            tpr_mean=np.mean(tprs, axis=0), tpr_sd=np.std(tprs, axis=0, ddof=1),
            subj_acc=subj_acc, perm_p_fdr=1.0, stars='',
        )

    base_keys = [m[0] for m in MODELS[1:]]
    ours_subj = stats['SiteDeconf_Equal']['subj_acc']
    raw_ps = [
        paired_sign_flip_perm(ours_subj - stats[bk]['subj_acc'], n_perm=50000, seed=20261124 + i)
        for i, bk in enumerate(base_keys)
    ]
    for bk, qv in zip(base_keys, bh_fdr(raw_ps)):
        stats[bk]['perm_p_fdr'] = float(qv)
        stats[bk]['stars'] = p_to_stars(float(qv))

    # --- Build IEEE TNSRE 2-panel figure ---
    fig = plt.figure(figsize=(11.6, 4.75), dpi=300)
    axA = fig.add_axes([0.132, 0.135, 0.435, 0.755])
    axB = fig.add_axes([0.655, 0.135, 0.325, 0.755])

    # =========================================================================
    # Panel (a): Diagnostic Accuracy Horizontal Bar Chart
    # =========================================================================
    acc_order = [m[0] for m in sorted(MODELS, key=lambda m: -stats[m[0]]['acc_mean'])]
    y_positions = []
    cur_y = 0.0
    for idx in range(len(acc_order)):
        if idx == 4:
            cur_y += 0.78
        y_positions.append(cur_y)
        cur_y += 1.0
    y_positions = np.array(y_positions)

    rng = np.random.default_rng(20261124)
    C_OURS = '#2B5B84'
    C_NORM = '#7FA1C3'
    C_NORM_EDGE = '#4A6E91'
    C_DEEP = '#C2CAD2'
    C_DEEP_EDGE = '#7F8C99'

    ours_acc = 100.0 * stats['SiteDeconf_Equal']['acc_mean']
    axA.axvline(ours_acc, color=C_OURS, lw=1.05, ls=':', alpha=0.62, zorder=1)

    for yi, k in zip(y_positions, acc_order):
        st = stats[k]
        acc_pct = 100.0 * st['acc_mean']
        sd_pct = 100.0 * st['acc_sd']
        seed_pcts = 100.0 * st['accs']

        if k == 'SiteDeconf_Equal':
            fc, ec, dot_c, alpha_b = C_OURS, '#1B3B5A', '#0E2439', 0.92
        elif st['tier'] == 'Normative':
            fc, ec, dot_c, alpha_b = C_NORM, C_NORM_EDGE, '#355370', 0.80
        else:
            fc, ec, dot_c, alpha_b = C_DEEP, C_DEEP_EDGE, '#566573', 0.80

        axA.barh(yi, acc_pct, height=0.64, color=fc, edgecolor=ec, linewidth=0.95, alpha=alpha_b, zorder=2)
        axA.errorbar(acc_pct, yi, xerr=sd_pct, fmt='none', ecolor='#1C2833', elinewidth=1.25, capsize=3.0, capthick=1.05, zorder=5)

        jit = rng.uniform(-0.14, 0.14, size=len(seed_pcts))
        axA.scatter(seed_pcts, yi + jit, s=15, color=dot_c, edgecolors='white', linewidths=0.35, alpha=0.72, zorder=4)

        x_txt = max(acc_pct + sd_pct, seed_pcts.max()) + 0.85
        if k == 'SiteDeconf_Equal':
            axA.text(x_txt, yi, f'{acc_pct:.2f}%', va='center', ha='left', fontsize=10.2, fontweight='bold', color=C_OURS)
        else:
            axA.text(x_txt, yi, f'{acc_pct:.2f}%', va='center', ha='left', fontsize=9.8, color='#2C3E50')
            if st['perm_p_fdr'] < 0.05:
                axA.text(x_txt + 6.0, yi + 0.05, st['stars'], va='center', ha='left', fontsize=10.8, fontweight='bold', color='#8E3534')
            else:
                axA.text(x_txt + 6.0, yi, f"P = {st['perm_p_fdr']:.3f}", va='center', ha='left', fontsize=9.0, color='#7F8C99', style='italic')

    div_y = 0.5 * (y_positions[3] + y_positions[4])
    axA.axhline(div_y, color='#ABB2B9', lw=0.9, ls='--', alpha=0.88, zorder=1)
    axA.text(46.0, div_y - 0.15, 'Normative modeling', fontsize=9.0, color='#4A6E91', style='italic', va='bottom', ha='left')
    axA.text(46.0, div_y + 0.18, 'Foundation & deep EEG', fontsize=9.0, color='#6C7A89', style='italic', va='top', ha='left')

    axA.set_yticks(y_positions)
    axA.set_yticklabels([stats[k]['label'] for k in acc_order], fontsize=10.8)
    axA.get_yticklabels()[0].set_fontweight('bold')
    axA.get_yticklabels()[0].set_color(C_OURS)

    axA.invert_yaxis()
    axA.set_xlim(45.0, 96.5)
    axA.set_xticks([50, 60, 70, 80, 90])
    axA.set_xlabel('Accuracy (%)', fontsize=11.4)
    axA.set_title('Diagnostic accuracy', fontsize=12.6, fontweight='bold', pad=12)
    axA.spines['top'].set_visible(False)
    axA.spines['right'].set_visible(False)
    axA.grid(axis='x', linestyle='--', lw=0.5, alpha=0.30)

    # =========================================================================
    # Panel (b): Multi-Model Mean ROC Curves (keeping AUROC +/- SD in legend)
    # =========================================================================
    roc_styles = {
        'SiteDeconf_Equal': dict(color='#2B5B84', lw=2.55, ls='-',  alpha=1.00, zo=10),
        'sa_cfm_flow_eq3':  dict(color='#B85D5A', lw=1.85, ls='-',  alpha=0.95, zo=8),
        'cvae_dual':        dict(color='#C09A58', lw=1.70, ls='--', alpha=0.92, zo=7),
        'gamlss_dual':      dict(color='#4E8C7F', lw=1.65, ls='-.', alpha=0.92, zo=6),
        'cbramod_mil':      dict(color='#7C6892', lw=1.60, ls='-',  alpha=0.88, zo=5),
        'labram_mil':       dict(color='#7F8C99', lw=1.20, ls='--', alpha=0.76, zo=4),
        'shallowconvnet':   dict(color='#8E9AA6', lw=1.20, ls=':',  alpha=0.76, zo=4),
        'eegconformer':     dict(color='#9AA6B2', lw=1.20, ls='-.', alpha=0.76, zo=3),
        'eegnet':           dict(color='#ABB6C2', lw=1.15, ls='--', alpha=0.74, zo=3),
        'medformer':        dict(color='#BDC6D0', lw=1.15, ls='-',  alpha=0.74, zo=2),
    }

    axB.plot([0, 1], [0, 1], color='#99A3A4', lw=1.0, ls=':', zorder=1)
    st_o = stats['SiteDeconf_Equal']
    axB.fill_between(
        fpr_grid,
        np.clip(st_o['tpr_mean'] - st_o['tpr_sd'], 0.0, 1.0),
        np.clip(st_o['tpr_mean'] + st_o['tpr_sd'], 0.0, 1.0),
        color='#5B84B1', alpha=0.20, edgecolor='none', zorder=3,
    )

    auc_order = [m[0] for m in sorted(MODELS, key=lambda m: -stats[m[0]]['auc_mean'])]
    handles, labels_leg = [], []
    for k in auc_order:
        st = stats[k]
        sty = roc_styles[k]
        line, = axB.plot(
            fpr_grid, st['tpr_mean'],
            color=sty['color'], lw=sty['lw'], ls=sty['ls'], alpha=sty['alpha'], zorder=sty['zo'],
        )
        handles.append(line)
        labels_leg.append(f"{st['label']} ({st['auc_mean']:.3f} ± {st['auc_sd']:.3f})")

    axB.set_xlim(-0.015, 1.015)
    axB.set_ylim(-0.015, 1.015)
    axB.set_aspect('equal', adjustable='box')
    axB.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    axB.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    axB.set_xlabel('False positive rate', fontsize=11.4)
    axB.set_ylabel('True positive rate', fontsize=11.4)
    axB.set_title('ROC curves', fontsize=12.6, fontweight='bold', pad=12)

    leg = axB.legend(
        handles, labels_leg, loc='lower right', frameon=True,
        facecolor='#FFFFFF', edgecolor='#D5DBDB', framealpha=0.95,
        fontsize=8.35, handlelength=1.8, labelspacing=0.30, borderpad=0.42,
        title='Model (AUROC ± SD)', title_fontsize=8.6,
    )
    leg.get_title().set_fontweight('bold')
    leg.get_texts()[0].set_fontweight('bold')
    leg.get_texts()[0].set_color(C_OURS)

    axB.spines['top'].set_visible(False)
    axB.spines['right'].set_visible(False)
    axB.grid(True, linestyle='--', lw=0.5, alpha=0.28)

    # Top-aligned IEEE panel labels (a) and (b)
    fig.text(0.018, 0.960, '(a)', fontsize=13.5, fontweight='bold', va='top', ha='left')
    fig.text(0.585, 0.960, '(b)', fontsize=13.5, fontweight='bold', va='top', ha='left')

    stem = 'fig_benchmark_acc_roc_v2'
    fig.savefig(OUT_DIR / f'{stem}.png', dpi=300, bbox_inches='tight', facecolor='white')
    fig.savefig(OUT_DIR / f'{stem}.pdf', bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f'Saved {OUT_DIR / (stem + ".png")} and .pdf successfully!')


if __name__ == '__main__':
    main()
