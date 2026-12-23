"""Generate Fig. 4: PD-vs.-HC classification benchmark on Iowa (N = 138).

Outputs:
  fig4_benchmark_acc_roc.{png,pdf}
"""
from __future__ import annotations

from denqr.config import load_config, resolve_path

_CFG = load_config()

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, roc_auc_score, roc_curve

BASE = resolve_path(_CFG['paths']['benchmarks_dir'])
DENQR_OUT = resolve_path(_CFG['paths']['results_dir'])
OUT_DIR = resolve_path(_CFG['paths']['figures_output_dir'])
OUT_DIR.mkdir(parents=True, exist_ok=True)

C_PRI = '#2B5B84'
C_S1_DARK = '#8E3534'
C_DARK = '#1C2833'

MODELS_FIG4 = [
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
    set_ieee_rc()
    sd = pd.read_csv(DENQR_OUT / 'iowa_denqr_branch_predictions.csv', float_precision='round_trip')
    s1 = pd.read_csv(BASE / 'normative_baselines' / 'normative_outer_predictions.csv', float_precision='round_trip')
    s2 = pd.read_csv(BASE / 'deep_and_foundation_baselines' / 'deep_fm_outer_predictions.csv', float_precision='round_trip')
    sa = pd.read_csv(BASE / 'sa_cfm_benchmark' / 'sa_cfm_iowa_outer_predictions.csv', float_precision='round_trip')

    ours = sd[['seed', 'fold', 'id', 'label']].copy()
    ours['input'] = 'SiteDeconf_Equal'
    ours['score'] = (sd['A'] + sd['B'] + sd['C']) / 3.0
    ours['prediction'] = (ours['score'] > 0.5).astype(int)

    keep_keys = [m[0] for m in MODELS_FIG4]
    df = pd.concat([
        ours,
        sa[sa['input'].isin(keep_keys)],
        s1[s1['input'].isin(keep_keys)],
        s2[s2['input'].isin(keep_keys)],
    ], ignore_index=True)

    piv_p = df.pivot(index=['seed', 'fold', 'id', 'label'], columns='input', values='prediction')
    piv_s = df.pivot(index=['seed', 'fold', 'id', 'label'], columns='input', values='score')

    y_all = piv_p.index.get_level_values('label').to_numpy().astype(int)
    seeds_all = piv_p.index.get_level_values('seed').to_numpy().astype(int)
    ids_all = piv_p.index.get_level_values('id').to_numpy()
    uniq_seeds = np.sort(np.unique(seeds_all))
    uniq_ids = np.unique(ids_all)

    fpr_grid = np.linspace(0.0, 1.0, 201)
    stats = {}
    for key, label, tier in MODELS_FIG4:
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

    base_keys = [m[0] for m in MODELS_FIG4[1:]]
    ours_subj = stats['SiteDeconf_Equal']['subj_acc']
    raw_ps = [
        paired_sign_flip_perm(ours_subj - stats[bk]['subj_acc'], n_perm=50000, seed=20261124 + i)
        for i, bk in enumerate(base_keys)
    ]
    for bk, qv in zip(base_keys, bh_fdr(raw_ps)):
        stats[bk]['perm_p_fdr'] = float(qv)
        stats[bk]['stars'] = p_to_stars(float(qv))

    fig = plt.figure(figsize=(10.5, 3.70), dpi=300, facecolor='white')
    axA = fig.add_axes([0.140, 0.160, 0.355, 0.720])
    axB = fig.add_axes([0.575, 0.160, 0.250, 0.720])

    acc_order = [m[0] for m in sorted(MODELS_FIG4, key=lambda m: -stats[m[0]]['acc_mean'])]
    y_positions = np.arange(len(acc_order), dtype=float)
    rng = np.random.default_rng(20261124)
    C_NORM = '#7FA1C3'
    C_NORM_EDGE = '#4A6E91'
    C_DEEP = '#C2CAD2'
    C_DEEP_EDGE = '#7F8C99'

    ours_acc = 100.0 * stats['SiteDeconf_Equal']['acc_mean']
    axA.axvline(ours_acc, color=C_PRI, lw=1.1, ls=':', alpha=0.62, zorder=1)

    for yi, k in zip(y_positions, acc_order):
        st = stats[k]
        acc_pct = 100.0 * st['acc_mean']
        sd_pct = 100.0 * st['acc_sd']
        seed_pcts = 100.0 * st['accs']
        if k == 'SiteDeconf_Equal':
            fc, ec, dot_c, alpha_b = C_PRI, '#1B3B5A', '#0E2439', 0.92
        elif st['tier'] == 'Normative':
            fc, ec, dot_c, alpha_b = C_NORM, C_NORM_EDGE, '#355370', 0.80
        else:
            fc, ec, dot_c, alpha_b = C_DEEP, C_DEEP_EDGE, '#566573', 0.80

        axA.barh(yi, acc_pct, height=0.64, color=fc, edgecolor=ec, linewidth=0.95, alpha=alpha_b, zorder=2)
        axA.errorbar(acc_pct, yi, xerr=sd_pct, fmt='none', ecolor=C_DARK, elinewidth=1.25, capsize=3.0, capthick=1.05, zorder=5)
        jit = rng.uniform(-0.14, 0.14, size=len(seed_pcts))
        axA.scatter(seed_pcts, yi + jit, s=16, color=dot_c, edgecolors='white', linewidths=0.35, alpha=0.72, zorder=4)

        x_txt = max(acc_pct + sd_pct, seed_pcts.max()) + 1.0
        if k == 'SiteDeconf_Equal':
            axA.text(x_txt, yi, f'{acc_pct:.2f}%', va='center', ha='left', fontsize=11.0, fontweight='bold', color=C_PRI)
        else:
            axA.text(x_txt, yi, f'{acc_pct:.2f}%', va='center', ha='left', fontsize=10.8, color='#2C3E50')
            if st['perm_p_fdr'] < 0.05:
                axA.text(x_txt + 9.8, yi + 0.06, st['stars'], va='center', ha='left', fontsize=11.6, fontweight='bold', color=C_S1_DARK)
            else:
                axA.text(x_txt + 9.8, yi, f"P = {st['perm_p_fdr']:.3f}", va='center', ha='left', fontsize=10.3, color='#6B7785', style='italic')

    axA.set_yticks(y_positions)
    axA.set_yticklabels([stats[k]['label'] for k in acc_order], fontsize=11.4)
    axA.get_yticklabels()[0].set_fontweight('bold')
    axA.get_yticklabels()[0].set_color(C_PRI)
    axA.invert_yaxis()
    axA.set_xlim(45.0, 106.5)
    axA.set_xticks([50, 60, 70, 80, 90])
    axA.tick_params(axis='x', labelsize=11.2)
    axA.set_xlabel('Accuracy (%)', fontsize=12.0, labelpad=4)
    axA.set_title('Classification accuracy', fontsize=12.8, fontweight='bold', pad=10)
    axA.spines['top'].set_visible(False)
    axA.spines['right'].set_visible(False)
    axA.grid(axis='x', linestyle='--', lw=0.55, alpha=0.30)

    roc_styles = {
        'SiteDeconf_Equal': dict(color='#2B5B84', lw=2.65, ls='-',  alpha=1.00, zo=10),
        'sa_cfm_flow_eq3':  dict(color='#B85D5A', lw=1.95, ls='-',  alpha=0.95, zo=8),
        'cvae_dual':        dict(color='#C09A58', lw=1.80, ls='--', alpha=0.92, zo=7),
        'gamlss_dual':      dict(color='#4E8C7F', lw=1.75, ls='-.', alpha=0.92, zo=6),
        'cbramod_mil':      dict(color='#7C6892', lw=1.65, ls='-',  alpha=0.88, zo=5),
        'labram_mil':       dict(color='#7F8C99', lw=1.25, ls='--', alpha=0.78, zo=4),
        'shallowconvnet':   dict(color='#8E9AA6', lw=1.25, ls=':',  alpha=0.78, zo=4),
        'eegconformer':     dict(color='#9AA6B2', lw=1.25, ls='-.', alpha=0.78, zo=3),
        'eegnet':           dict(color='#ABB6C2', lw=1.20, ls='--', alpha=0.76, zo=3),
        'medformer':        dict(color='#BDC6D0', lw=1.20, ls='-',  alpha=0.76, zo=2),
    }

    axB.plot([0, 1], [0, 1], color='#99A3A4', lw=1.0, ls=':', zorder=1)
    st_o = stats['SiteDeconf_Equal']
    axB.fill_between(
        fpr_grid,
        np.clip(st_o['tpr_mean'] - st_o['tpr_sd'], 0.0, 1.0),
        np.clip(st_o['tpr_mean'] + st_o['tpr_sd'], 0.0, 1.0),
        color='#5B84B1', alpha=0.20, edgecolor='none', zorder=3,
    )

    auc_order = [m[0] for m in sorted(MODELS_FIG4, key=lambda m: -stats[m[0]]['auc_mean'])]
    handles, labels_leg = [], []
    for k in auc_order:
        st = stats[k]
        sty = roc_styles[k]
        line, = axB.plot(fpr_grid, st['tpr_mean'], color=sty['color'], lw=sty['lw'],
                         ls=sty['ls'], alpha=sty['alpha'], zorder=sty['zo'])
        handles.append(line)
        labels_leg.append(f"{st['label']} ({st['auc_mean']:.3f})")

    axB.set_xlim(-0.015, 1.015)
    axB.set_ylim(-0.015, 1.015)
    axB.set_aspect('equal', adjustable='box')
    axB.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    axB.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    axB.tick_params(labelsize=11.0)
    axB.set_xlabel('False positive rate', fontsize=12.0, labelpad=4)
    axB.set_ylabel('True positive rate', fontsize=12.0, labelpad=4)
    axB.set_title('ROC curves', fontsize=12.8, fontweight='bold', pad=10)
    axB.spines['top'].set_visible(False)
    axB.spines['right'].set_visible(False)
    axB.grid(True, linestyle='--', lw=0.55, alpha=0.28)

    leg = axB.legend(
        handles, labels_leg, loc='center left', bbox_to_anchor=(1.03, 0.50),
        frameon=True, facecolor='#FFFFFF', edgecolor='#D5DBDB', framealpha=0.96,
        fontsize=10.6, handlelength=1.6, labelspacing=0.30, borderpad=0.45, handletextpad=0.40,
        title='Model (AUROC)', title_fontsize=10.8,
    )
    leg.get_title().set_fontweight('bold')
    leg.get_texts()[0].set_fontweight('bold')
    leg.get_texts()[0].set_color(C_PRI)

    fig.text(0.012, 0.965, '(a)', fontsize=14.0, fontweight='bold', va='top', ha='left')
    fig.text(0.515, 0.965, '(b)', fontsize=14.0, fontweight='bold', va='top', ha='left')

    stem = 'fig4_benchmark_acc_roc'
    fig.savefig(OUT_DIR / f'{stem}.png', dpi=300, bbox_inches='tight', pad_inches=0.06, facecolor='white')
    fig.savefig(OUT_DIR / f'{stem}.pdf', bbox_inches='tight', pad_inches=0.06, facecolor='white')
    plt.close(fig)
    print(f'Saved: {OUT_DIR / stem}.png')
    print(f'Saved: {OUT_DIR / stem}.pdf')


if __name__ == '__main__':
    main()
