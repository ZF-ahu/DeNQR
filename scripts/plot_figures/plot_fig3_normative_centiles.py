"""IEEE TNSRE-compliant 2x3 Lifespan EEG Normative Centile Chart v2 (Full-Cohort View):
  fig_normative_centile_charts_fullcohort_v2.{png,pdf}

DOES NOT overwrite the original fig_normative_centile_charts_fullcohort.{png,pdf}.
Upgrades vs v1:
  - Option A minimal-text IEEE TNSRE design: removed all 6 three-line gray stat boxes;
    kept clean borderless 'Male' / 'Female' labels inside each subplot (full z-score &
    >95th percentages moved to Caption).
  - Single-line 2-word column titles ('Spectral power', 'Functional connectivity', 'CBraMod latent').
  - Parenthesized panel labels (a)-(f), print-scaled typography (>= 7.5 pt at 18.2 cm width).
  - Bottom legend updated to '50th centile (DeNQR)' with sample sizes moved to Caption.
  - Unified Morandi HC/PD palette (#2B5B84 / #B85D5A) matching Figs. 4-5.
"""
import json
import sys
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
from threadpoolctl import threadpool_limits
import torch

from denqr.normative import ConditionalDiagonalPotential, FrozenQuantileMap, PICNNPotential

SD_DIR = resolve_path(_CFG['paths']['denqr_artifacts_dir'])
NORM = resolve_path(_CFG['paths']['normative_reference_dir'])
CB_CNQR_DIR = NORM.parent / 'cb_pca24_cnqr_v1'
FIG_DIR = resolve_path(_CFG['paths']['figures_output_dir'])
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

# Unified Morandi SCI palette matching Figs. 4-5
C_BAND = '#5B7C99'
C_MED = '#1B2A38'
C_EDGE = '#4A657B'
C_HIST = '#9AA7B4'
C_HC = '#2B5B84'      # Unified steel navy
C_PD = '#B85D5A'      # Unified muted terracotta
C_GRID = '#D5D8DC'


def load_custom_model(folder: Path):
    spec = json.loads((folder / 'model.json').read_text(encoding='utf-8'))
    d = len(spec['features'])
    arch = spec.get('architecture', 'conditional_diagonal')
    if arch == 'conditional_diagonal':
        model = ConditionalDiagonalPotential(d, spec['conditions_dim'], spec['width']).double()
    else:
        model = PICNNPotential(d, spec['conditions_dim'], spec['width']).double()
    model.load_state_dict(torch.load(folder / 'best_state.pt', weights_only=True))
    model.eval()
    return model, spec


def compute_centile_curves(folder: Path, ages_grid: np.ndarray, sex_str: str, draws: int = 4096):
    torch.set_default_dtype(torch.float64)
    model, spec = load_custom_model(folder)
    d = len(spec['features'])
    n = len(ages_grid)
    tf = spec['transform']
    cond_spec = tf['condition']
    age_z = (ages_grid.astype(np.float64) - cond_spec['age_mean']) / cond_spec['age_scale']
    sex_v = np.full(n, 1.0 if sex_str.upper() == 'M' else 0.0, dtype=np.float64)
    cond = np.column_stack([age_z, sex_v])
    engine = FrozenQuantileMap(model, np.asarray(tf['reverse'], dtype=np.float64), cond)
    engine.validate()

    max_dim = max(128, d, spec.get('reference_dimension', 128))
    ref = torch.as_tensor(
        np.random.default_rng(spec['reference_seed']).standard_normal((draws, max_dim))[:, :d],
        dtype=torch.float64,
    )
    tf = spec['transform']
    mean = np.asarray(tf['mean'], dtype=np.float64)
    scale = np.asarray(tf['scale'], dtype=np.float64)
    reverse = np.asarray(tf['reverse'], dtype=np.float64)

    q05 = np.empty((n, d), dtype=np.float64)
    q50 = np.empty((n, d), dtype=np.float64)
    q95 = np.empty((n, d), dtype=np.float64)
    for start in range(0, n, 16):
        take = np.arange(start, min(start + 16, n))
        samples_std = engine.quantile(ref, take).numpy() @ reverse
        samples_phys = samples_std * scale + mean
        q05[take] = np.quantile(samples_phys, 0.05, axis=1)
        q50[take] = np.quantile(samples_phys, 0.50, axis=1)
        q95[take] = np.quantile(samples_phys, 0.95, axis=1)
    return q05, q50, q95


def main():
    # 1. Held-out healthy historical controls (N = 163: 74M / 89F), site-adjusted
    manifest = pd.read_csv(NORM / 'selected_manifest.csv', float_precision='round_trip')
    hist_mask = manifest['feature_role'].eq('healthy_historical').to_numpy()
    hist_meta = manifest.loc[hist_mask].reset_index(drop=True)
    hist_ages = hist_meta['age'].to_numpy(np.float64)
    hist_sites = hist_meta['site'].astype(str).to_numpy()
    hist_sex = hist_meta['sex'].astype(str).str.upper().to_numpy()

    spec128 = json.loads((SD_DIR / 'fusion128_sitedeconf' / 'refit' / 'model.json').read_text(encoding='utf-8'))
    feat128 = spec128['features']
    h128_df = pd.read_csv(NORM / 'healthy_inputs_fusion128.csv', float_precision='round_trip')
    raw_h128 = h128_df.loc[hist_mask, feat128].to_numpy(np.float64)
    off128 = np.load(SD_DIR / 'fusion128_sitedeconf' / 'site_deconf_offsets.npz', allow_pickle=True)
    s128_map = {str(s): off128['offsets'][i] for i, s in enumerate(off128['sites'])}
    hist_128_deconf = raw_h128 - np.vstack([s128_map[s] for s in hist_sites])

    pca = np.load(CB_CNQR_DIR / 'pca_transform.npz', allow_pickle=False)
    cbh = np.load(CB_CNQR_DIR / 'healthy1098_cbramod_regions.npz', allow_pickle=True)
    raw_h24_all = ((cbh['full100'].astype(np.float64) - pca['scaler_mean']) / pca['scaler_scale'] - pca['pca_mean']) @ pca['pca_components'].T
    raw_h24 = raw_h24_all[hist_mask]
    off24 = np.load(SD_DIR / 'cb_pca24_sitedeconf' / 'site_deconf_offsets.npz', allow_pickle=True)
    s24_map = {str(s): off24['offsets'][i] for i, s in enumerate(off24['sites'])}
    hist_24_deconf = raw_h24 - np.vstack([s24_map[s] for s in hist_sites])

    # 2. Load ALL Iowa subjects (N = 138: 45 HC, 93 PD)
    iw = np.load(SD_DIR / 'iowa_sitedeconf_inputs.npz', allow_pickle=False)
    y_iw = iw['labels'].astype(int)
    demo_iw = iw['demo'].astype(np.float64)
    age_iw = demo_iw[:, 0]
    sex_iw = np.where(demo_iw[:, 1] > 0.5, 'M', 'F')
    raw128_iw = iw['raw128'][:, 0, :].astype(np.float64)
    raw24_iw = iw['raw24_parts'][:, 0, :].astype(np.float64)

    # 3. Compute exact frozen conditional centiles (18..83 yrs) for Male & Female
    ages_grid = np.linspace(18.0, 83.0, 66)
    curves = {}
    with threadpool_limits(limits=1):
        for sx in ('M', 'F'):
            q05_128, q50_128, q95_128 = compute_centile_curves(SD_DIR / 'fusion128_sitedeconf' / 'refit', ages_grid, sx, draws=4096)
            q05_24, q50_24, q95_24 = compute_centile_curves(SD_DIR / 'cb_pca24_sitedeconf' / 'refit', ages_grid, sx, draws=4096)
            curves[sx] = {'128': (q05_128, q50_128, q95_128), '24': (q05_24, q50_24, q95_24)}

    f_pow = feat128.index('log10_uV2_P7_theta')
    f_con = feat128.index('dbsq_wpli__alpha__central__parietal')
    f_cb = 13  # cb_pc14

    col_specs = [
        dict(
            key='pow', model_k='128', fidx=f_pow,
            title='Spectral power',
            ylabel=r'P7 $\theta$ power ($\log_{10}\,\mu\mathrm{V}^2$)',
            hist_arr=hist_128_deconf[:, f_pow], raw_iw=raw128_iw[:, f_pow],
            ylim=(-0.95, 2.35),
        ),
        dict(
            key='con', model_k='128', fidx=f_con,
            title='Functional connectivity',
            ylabel=r'C–P $\alpha$ wPLI',
            hist_arr=hist_128_deconf[:, f_con], raw_iw=raw128_iw[:, f_con],
            ylim=(-0.05, 0.37),
        ),
        dict(
            key='cb', model_k='24', fidx=f_cb,
            title='CBraMod latent',
            ylabel='CBraMod PC14',
            hist_arr=hist_24_deconf[:, f_cb], raw_iw=raw24_iw[:, f_cb],
            ylim=(-10.5, 18.0),
        ),
    ]

    row_specs = [
        ('M', 'Male', ('(a)', '(b)', '(c)')),
        ('F', 'Female', ('(d)', '(e)', '(f)')),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(12.2, 6.55), dpi=300, sharex=True, facecolor='white')
    plt.subplots_adjust(left=0.075, right=0.962, top=0.915, bottom=0.150, wspace=0.31, hspace=0.18)

    for r_idx, (sx, row_lbl, letters) in enumerate(row_specs):
        h_mask = hist_sex == sx
        h_ages_s = hist_ages[h_mask]
        iw_hc_m = (y_iw == 0) & (sex_iw == sx)
        iw_pd_m = (y_iw == 1) & (sex_iw == sx)

        for c_idx, cs in enumerate(col_specs):
            ax = axes[r_idx, c_idx]
            q05, q50, q95 = [arr[:, cs['fidx']] for arr in curves[sx][cs['model_k']]]
            hy = cs['hist_arr'][h_mask]

            # 1. Central 90% Reference Interval (5th-95th)
            ax.fill_between(ages_grid, q05, q95, color=C_BAND, alpha=0.17, edgecolor='none', zorder=1)

            # 2. Held-out HC background circles
            ax.scatter(h_ages_s, hy, color=C_HIST, s=18, marker='o', alpha=0.52, edgecolors='none', zorder=2)

            # 3. ALL Iowa HC & ALL Iowa PD circles (unified Morandi palette)
            ax.scatter(
                age_iw[iw_hc_m], cs['raw_iw'][iw_hc_m],
                color=C_HC, s=28, marker='o', alpha=0.82,
                edgecolors='white', linewidths=0.45, zorder=4,
            )
            ax.scatter(
                age_iw[iw_pd_m], cs['raw_iw'][iw_pd_m],
                color=C_PD, s=28, marker='o', alpha=0.78,
                edgecolors='white', linewidths=0.45, zorder=5,
            )

            # 4. Crisp reference centile curves
            ax.plot(ages_grid, q95, color=C_EDGE, lw=1.35, ls='--', alpha=0.92, zorder=6)
            ax.plot(ages_grid, q05, color=C_EDGE, lw=1.35, ls='--', alpha=0.92, zorder=6)
            ax.plot(ages_grid, q50, color=C_MED, lw=2.15, ls='-', zorder=7)

            # Right-edge centile labels
            ax.text(84.2, q95[-1], '95th', fontsize=8.8, color=C_EDGE, va='center', ha='left', fontweight='bold')
            ax.text(84.2, q50[-1], '50th', fontsize=8.8, color=C_MED, va='center', ha='left', fontweight='bold')
            ax.text(84.2, q05[-1], '5th', fontsize=8.8, color=C_EDGE, va='center', ha='left', fontweight='bold')

            # Option A minimal borderless sex tag in clean upper-left
            ax.text(
                0.04, 0.94, row_lbl,
                transform=ax.transAxes, ha='left', va='top',
                fontsize=10.5, fontweight='bold', color='#2C3E50', zorder=9,
            )

            ax.set_xlim(15.5, 86.0)
            ax.set_ylim(*cs['ylim'])
            ax.set_xticks([20, 35, 50, 65, 80])
            ax.set_ylabel(cs['ylabel'], fontsize=10.6, fontweight='bold')
            if r_idx == 1:
                ax.set_xlabel('Age (years)', fontsize=10.8)

            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
            ax.grid(axis='y', ls='--', lw=0.5, color=C_GRID, alpha=0.55, zorder=0)
            ax.set_axisbelow(True)

            # Single-line 2-word column titles on top row only
            if r_idx == 0:
                ax.set_title(cs['title'], fontsize=12.0, fontweight='bold', color='#1A1A1A', pad=12)

            # Parenthesized IEEE panel label (a)-(f)
            ax.text(
                -0.19, 1.07 if r_idx == 0 else 1.04, letters[c_idx],
                transform=ax.transAxes, fontsize=12.6, fontweight='bold',
                va='bottom', ha='left', color='#1A1A1A',
            )

    # Clean bottom legend (DeNQR model name, no redundant sample-size clutter)
    handles = [
        Line2D([0], [0], color=C_MED, lw=2.15, label='50th centile (DeNQR)'),
        Patch(facecolor=C_BAND, alpha=0.22, edgecolor=C_EDGE, ls='--', lw=1.0, label='5th–95th centile (90% RI)'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor=C_HIST, markersize=6.4, alpha=0.75, label='Held-out HC'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor=C_HC, markeredgecolor='white', markersize=7.2, label='Iowa HC'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor=C_PD, markeredgecolor='white', markersize=7.2, label='Iowa PD'),
    ]
    fig.legend(
        handles=handles, loc='lower center', bbox_to_anchor=(0.515, 0.025),
        ncol=5, frameon=False, fontsize=10.2, handlelength=1.7, handletextpad=0.45, columnspacing=1.55,
    )

    stem = 'fig_normative_centile_charts_fullcohort_v2'
    out_png = FIG_DIR / f'{stem}.png'
    out_pdf = FIG_DIR / f'{stem}.pdf'

    fig.savefig(out_png, dpi=300, bbox_inches='tight', facecolor='white')
    fig.savefig(out_pdf, bbox_inches='tight', facecolor='white')
    plt.close(fig)


if __name__ == '__main__':
    main()
