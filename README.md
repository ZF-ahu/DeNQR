# DeNQR: A Deconfounded Normative Quantile Regression Model of Resting EEG for Individualized Heterogeneity and Cognitive Stratification in Parkinson's Disease

Official code release for **DeNQR** (*Deconfounded Normative Quantile Regression*), a resting EEG normative modeling framework trained on four public healthy cohorts (N = 1,098) that decouples multi-site healthy distribution modeling from downstream Parkinson's disease (PD) classification, individualized deviation profiling, and unsupervised cognitive stratification.

---

## Repository Structure

```text
DeNQR/
├── configs/
│   └── default_paths.yaml                      # Centralized dataset, checkpoint, and output paths
├── denqr/                                      # Core DeNQR library
│   ├── config.py                               # YAML configuration loader
│   ├── features.py                             # 68D Welch PSD, 60D debiased squared wPLI, 24D frozen CBraMod
│   ├── normative.py                            # OLS site deconfounding, conditional diagonal PICNN, FrozenQuantileMap
│   ├── classifier.py                           # Equal-weight 3-branch ensemble (Branch A LR, Branch B LDA, Branch C MIL)
│   ├── subtyping.py                            # 10x5 OOF consensus K=2 PD stratification & locked-centroid transfer
│   └── stats.py                                # Subject-level sign-flip permutation, BH-FDR, Freedman-Lane ANCOVA
├── baselines/                                  # Benchmark comparison baselines (Table II and Fig. 4)
│   ├── eeg_models.py                           # EEGNet, ShallowConvNet, EEGConformer, Medformer, LaBraM, CBraMod (MIL)
│   └── sa_cfm.py                               # SA-CFM (StructuredTokenFlow) on matched 128D and 24D features
├── scripts/                                    # End-to-end experiment & figure reproduction scripts
│   ├── reproduce_all.py                        # One-click CLI (--mode demo | --check-data | --mode full)
│   ├── 00_extract_features.py                  # Sections II-A--II-B: Extract 128D PSD+wPLI & 24D CBraMod features
│   ├── 01_train_normative.py                   # Section III-A: Multi-site DeNQR normative training & calibration
│   ├── 02_run_benchmarks_and_ablations.py      # Sections III-C--III-D: Iowa 10x5 CV benchmarks & ablations (Tables II--III)
│   ├── 03_eval_external_telaviv.py             # Section III-F: Independent Tel Aviv cohort evaluation (10x5 CV)
│   ├── 04_pd_subtyping.py                      # Section III-E: Iowa PD stratification & locked-centroid Tel Aviv transfer
│   └── plot_figures/                           # Publication figure scripts (Figs. 2--8)
│       ├── plot_fig2_calibration.py            # Fig. 2: Multi-site normative calibration (N = 163 held-out controls)
│       ├── plot_fig3_neurophys_atlas.py        # Fig. 3: Neurophysiological deviation atlas & heterogeneity on Iowa
│       ├── plot_fig4_benchmark_acc_roc.py      # Fig. 4: PD-vs.-HC classification benchmark on Iowa (Table II)
│       ├── plot_fig5_interpretability.py       # Fig. 5: 24D latent interpretability & window-level MIL dynamics
│       ├── plot_fig6_window_occupancy.py       # Fig. 6: Full-cohort 2-s window occupancy in 24D PCA space
│       ├── plot_fig7_clinical_stratification.py# Fig. 7: Clinical stratification & severity axes (Iowa & Tel Aviv)
│       └── plot_fig8_external_complementarity.py # Fig. 8: Subtype burden, cross-site concordance & branch complementarity
├── examples/
│   └── run_synthetic_demo.py                   # ~10-second end-to-end verification on synthetic data
├── requirements.txt
└── LICENSE
```

---

## Installation

Python 3.10+ with PyTorch is recommended:

```bash
conda create -n denqr python=3.10 -y
conda activate denqr
pip install -r requirements.txt
# Optional (only needed for end-to-end deep learning baselines in baselines/eeg_models.py):
pip install braindecode>=0.8.1
```

---

## Quick Verification (One-Click Synthetic Demo — ~10 Seconds)

Run the self-contained synthetic demo to verify every core module (`features`, `normative` with `AdamW` + `FrozenQuantileMap` autograd parity, equal-weight 3-branch classifier, subject-level permutation tests, OOF PD stratification, locked-centroid transfer, and matched-input `Medformer` / `SA-CFM` baselines) without downloading external EEG datasets:

```bash
python scripts/reproduce_all.py --mode demo
```

---

## Data, Ethics & Pretrained Weights Availability

All EEG datasets analyzed in this study are publicly available, de-identified human resting EEG cohorts approved by their respective institutional review boards in their original studies; no new human data were collected. Raw EEG recordings, clinical metadata tables, and third-party foundation-model weights are **not redistributed** in this repository.

1. **Public Healthy Reference Cohorts (N = 1,098: 779 train / 156 calibration / 163 held-out test)**:
   - **CHBMP** (N = 185), **Dortmund Vital Study** (N = 605), **MCEF** (N = 138), and **TDBRAIN** (N = 170)
2. **Independent Clinical PD Cohorts**:
   - **Primary Iowa Cohort**: OpenNeuro `ds004584` (N = 138: 93 PD, 45 HC)
   - **External Tel Aviv Cohort**: OpenNeuro `ds007526` (N = 128: 100 PD, 28 HC)
3. **Pretrained EEG Foundation Models**:
   - **CBraMod** (*used in DeNQR's 24D latent branch and as the Table II / Fig. 4 CBraMod baseline*): [https://github.com/wjq-learning/CBraMod](https://github.com/wjq-learning/CBraMod)
   - **LaBraM** (*optional; used only as a Table II / Fig. 4 foundation-model comparison baseline, not part of DeNQR*): [https://huggingface.co/braindecode/labram-pretrained](https://huggingface.co/braindecode/labram-pretrained)

After downloading the datasets locally, extract features via `scripts/00_extract_features.py`, update paths in [`configs/default_paths.yaml`](configs/default_paths.yaml) (or export `DENQR_CONFIG=/path/to/your_config.yaml`), and check readiness:

```bash
python scripts/reproduce_all.py --check-data --config configs/default_paths.yaml
```

---

## Reproducing Paper Experiments & Figures

Run the full pipeline in one command (optionally regenerating Figs. 2--8):

```bash
python scripts/reproduce_all.py --mode full --config configs/default_paths.yaml --with-figures --device cuda
```

Or run individual stages step by step:

```bash
# 1. Train 128D and 24D DeNQR normative models (Section III-A)
python scripts/01_train_normative.py --config configs/default_paths.yaml

# 2. Run Iowa 10-seed x 5-fold benchmarks, ablations & permutation tests (Sections III-C--III-D; Tables II--III)
python scripts/02_run_benchmarks_and_ablations.py --config configs/default_paths.yaml

# 3. Evaluate on the independent Tel Aviv cohort via 10-seed x 5-fold CV (Section III-F)
python scripts/03_eval_external_telaviv.py --config configs/default_paths.yaml

# 4. Run Iowa OOF PD stratification & Tel Aviv locked-centroid validation (Section III-E)
python scripts/04_pd_subtyping.py --config configs/default_paths.yaml

# 5. Regenerate publication figures Figs. 2--8 (PDF + 300 dpi PNG)
python scripts/plot_figures/plot_fig2_calibration.py
python scripts/plot_figures/plot_fig3_neurophys_atlas.py
python scripts/plot_figures/plot_fig4_benchmark_acc_roc.py
python scripts/plot_figures/plot_fig5_interpretability.py
python scripts/plot_figures/plot_fig6_window_occupancy.py
python scripts/plot_figures/plot_fig7_clinical_stratification.py
python scripts/plot_figures/plot_fig8_external_complementarity.py
```

---

## Citation

If you find this repository helpful in your research, please cite our manuscript:

```bibtex
@article{hu2026denqr,
  author  = {Shiang Hu and Zhuofan Shi and Ruibo Xi and Keyan Yang and Zhao Lv},
  title   = {{DeNQR}: A Deconfounded Normative Quantile Regression Model of Resting {EEG} for Individualized Heterogeneity and Cognitive Stratification in {Parkinson's} Disease},
  journal = {IEEE Transactions on Neural Systems and Rehabilitation Engineering},
  year    = {2026},
  note    = {Manuscript under review}
}
```

## License

Released under the [MIT License](LICENSE).
