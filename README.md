# DeNQR: Site-Deconfounded Conditional Neural Quantile Regression for Multi-Site EEG Normative Modeling in Parkinson's Disease

Official code release for **DeNQR** (*Site-Deconfounded Conditional Neural Quantile Regression*), a multi-site EEG normative modeling framework combining biological-preserving site deconfounding, neurophysiological spectral/connectivity deviations (128D), frozen EEG foundation-model latent deviations (24D), multiscale three-branch classification, and zero-leakage Parkinson's disease (PD) subtyping.

---

## Repository Structure

```text
DeNQR-release/
├── configs/
│   └── default_paths.yaml                # Centralized dataset, checkpoint, and output paths
├── denqr/                                # Core DeNQR library
│   ├── config.py                         # YAML configuration loader
│   ├── features.py                       # 68D Welch PSD, 60D debiased squared wPLI, CBraMod 24D
│   ├── normative.py                      # Site deconfounding, PICNN semi-dual OT, FrozenQuantileMap
│   ├── classifier.py                     # 3-branch fusion (Branch A LR, Branch B LDA, Branch C MIL)
│   ├── subtyping.py                      # 10x5 OOF consensus K=2 PD subtyping & locked-centroid transfer
│   └── stats.py                          # Subject-level sign-flip permutation, BH-FDR, Freedman-Lane ANCOVA
├── baselines/                            # Benchmark comparison baselines (Table I)
│   ├── eeg_models.py                     # EEGNet, ShallowFBCSPNet, EEGConformer, Medformer, LaBraM (MIL), CBraMod (MIL)
│   └── sa_cfm.py                         # Structure-Aware Transformer Flow Matching (SA-CFM)
├── scripts/                              # End-to-end experiment & figure reproduction scripts
│   ├── reproduce_all.py                  # One-click CLI (--mode demo | --check-data | --mode full)
│   ├── 00_extract_features.py            # Section II.A-B: Extract 128D PSD+wPLI & 24D CBraMod features
│   ├── 01_train_normative.py             # Section III.A: Multi-site DeNQR normative training & calibration
│   ├── 02_run_benchmarks_and_ablations.py# Section III.C-D: 10x5 CV benchmarks, ablations & permutation tests
│   ├── 03_eval_external_telaviv.py       # Section III.E: Independent Tel Aviv cohort evaluation (10x5 CV)
│   ├── 04_pd_subtyping.py                # Section III.F: Discovery subtyping & locked-centroid transfer
│   └── plot_figures/                     # Publication-grade figure scripts (Figs. 2-8 & S1)
├── examples/
│   └── run_synthetic_demo.py             # 10-second end-to-end verification on synthetic data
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

Run the self-contained synthetic demo to verify every module (`features`, `normative`, `FrozenQuantileMap` autograd parity, 3-branch classifier, permutation tests, OOF subtyping, locked-centroid transfer, and baseline models) without downloading external EEG datasets:

```bash
python scripts/reproduce_all.py --mode demo
```

---

## Data & Pretrained Weights Availability

Raw EEG recordings, clinical metadata tables, and third-party foundation-model weights are **not redistributed** in this repository due to data-use agreements and repository size limits.

1. **Public Healthy Reference & Clinical EEG Cohorts**:
   - **CHBMP**, **Dortmund Vital Study**, **MCEF**, **TDBRAIN** (healthy multi-site normative reference)
   - **Iowa PD Cohort** (`ds004584`, OpenNeuro)
   - **Tel Aviv Independent PD Cohort** (`ds007526`, OpenNeuro)
2. **Pretrained EEG Foundation Models** (optional, for extracting 24D deep latent embeddings or running foundation-model baselines):
   - **CBraMod**: [https://github.com/wjq-learning/CBraMod](https://github.com/wjq-learning/CBraMod)
   - **LaBraM**: [https://huggingface.co/braindecode/labram-pretrained](https://huggingface.co/braindecode/labram-pretrained)

After downloading datasets locally, extract features via `scripts/00_extract_features.py`, update paths in [`configs/default_paths.yaml`](configs/default_paths.yaml) (or export `DENQR_CONFIG=/path/to/your_config.yaml`), and check readiness:

```bash
python scripts/reproduce_all.py --check-data --config configs/default_paths.yaml
```

---

## Reproducing Paper Experiments & Figures

Run the entire pipeline in one command (optionally regenerating all publication figures):

```bash
python scripts/reproduce_all.py --mode full --config configs/default_paths.yaml --with-figures --device cuda
```

Or run individual stages step by step:

```bash
# 1. Train 128D and 24D DeNQR normative models (Section III.A)
python scripts/01_train_normative.py --config configs/default_paths.yaml

# 2. Run 10-seed x 5-fold benchmarks, ablations & permutation tests (Sections III.C-D)
python scripts/02_run_benchmarks_and_ablations.py --config configs/default_paths.yaml

# 3. Evaluate on the independent Tel Aviv cohort via 10-seed x 5-fold CV (Section III.E)
python scripts/03_eval_external_telaviv.py --config configs/default_paths.yaml

# 4. Run OOF PD subtyping in Iowa & locked-centroid validation in Tel Aviv (Section III.F)
python scripts/04_pd_subtyping.py --config configs/default_paths.yaml

# 5. Regenerate publication figures (PDF + 300 dpi PNG)
python scripts/plot_figures/plot_fig2_deconfounding_calibration.py
python scripts/plot_figures/plot_fig4_neurophys_deviation_atlas.py
python scripts/plot_figures/plot_fig5_deep_interpretability.py
python scripts/plot_figures/plot_fig6_benchmark_acc_roc.py
python scripts/plot_figures/plot_fig7_clinical_stratification.py
python scripts/plot_figures/plot_fig8_heterogeneity_complementarity.py
```

---

## Citation

If you find this repository helpful in your research, please cite our manuscript:

```bibtex
@misc{denqr2026,
  title  = {Site-Deconfounded Conditional Neural Quantile Regression for Multi-Site EEG Normative Modeling in Parkinson's Disease},
  author = {DeNQR Authors},
  year   = {2026},
  note   = {Manuscript under review}
}
```

## License

Released under the [MIT License](LICENSE).
