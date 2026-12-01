# Baseline Models

This directory contains the benchmark comparison baselines reported alongside **DeNQR** in Table I and Fig. 6:

- **`eeg_models.py`**:
  - End-to-end EEG deep learning architectures: `EEGNet`, `ShallowFBCSPNet`, `EEGConformer`, `Medformer`.
  - Pretrained EEG foundation-model baselines (best-performing frozen feature + Gated-Attention MIL protocol): `LaBraMFrozenMIL` (`LaBraM (MIL)`) and `CBraModFrozenMIL` (`CBraMod (MIL)`).
- **`sa_cfm.py`**: Structure-Aware Transformer Flow Matching (`SA-CFM`) normative modeling baseline on 27-dimensional EEG microstate features with RK4 reverse ODE integration.

## Third-Party Weights & Attribution

Pretrained foundation-model weights are **not redistributed** in this repository. Please download them from their official sources and update `configs/default_paths.yaml`:

- **CBraMod**: https://github.com/wjq-learning/CBraMod
- **LaBraM**: https://huggingface.co/braindecode/labram-pretrained (via `braindecode`)
- **EEGNet / ShallowConvNet / EEGConformer**: provided via [`braindecode`](https://braindecode.org/)
