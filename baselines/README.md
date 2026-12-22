# Baseline Models

This directory contains the benchmark comparison baselines reported alongside **DeNQR** in Table II and Fig. 4:

- **`eeg_models.py`**:
  - End-to-end EEG deep learning architectures: `EEGNet`, `ShallowConvNet` (`ShallowFBCSPNet`), `EEGConformer`, and `Medformer`.
  - Frozen pretrained EEG foundation-model baselines with Gated-Attention MIL: `LaBraMFrozenMIL` (`LaBraM`) and `CBraModFrozenMIL` (`CBraMod`).
- **`sa_cfm.py`**:
  - Structure-Aware Transformer Flow Matching (`StructuredTokenFlow`, `SA-CFM`) normative baseline operating on the **same 128D neurophysiological features (8 band/modality tokens) and 24D frozen CBraMod latent features (4 tokens)** as DeNQR, conditioned on age and sex with 50-step RK4 backward ODE integration, and paired with the same downstream three-branch classifier.

## Third-Party Weights & Attribution

Pretrained foundation-model weights are **not redistributed** in this repository. Please download them from their official sources and update `configs/default_paths.yaml`:

- **CBraMod**: https://github.com/wjq-learning/CBraMod
- **LaBraM**: https://huggingface.co/braindecode/labram-pretrained (via `braindecode`)
- **EEGNet / ShallowConvNet / EEGConformer**: provided via [`braindecode`](https://braindecode.org/)
