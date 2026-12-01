# Baseline Models

This directory contains the benchmark baseline implementations compared against **DeNQR** in Table I, Fig. 6, and Supplementary Table S2:

- **`eeg_models.py`**: End-to-end EEG deep learning architectures (`EEGNet`, `ShallowFBCSPNet`, `EEGConformer`, `Medformer`) and EEG foundation model adapters (`LaBraM`, `CBraMod` linear-probing and last-2-block fine-tuning).
- **`sa_cfm.py`**: Structure-Aware Transformer Flow Matching (`SA-CFM`) normative modeling baseline on 27-dimensional EEG microstate features with RK4 inverse ODE integration.

## Third-Party Weights & Attribution

Pretrained foundation model weights are **not redistributed** in this repository. Please download them from their official sources and point `configs/default_paths.yaml` to the downloaded directories:

- **CBraMod**: https://github.com/wjq-learning/CBraMod
- **LaBraM**: https://huggingface.co/braindecode/labram-pretrained (via `braindecode`)
- **EEGNet / ShallowConvNet / EEGConformer**: provided via [`braindecode`](https://braindecode.org/)
