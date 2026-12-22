"""Benchmark comparison baselines reported alongside DeNQR (Table II and Fig. 4)."""

from baselines.eeg_models import CBraModFrozenMIL, LaBraMFrozenMIL, Medformer, build_eeg_baseline
from baselines.sa_cfm import (
    OTCFMLoss,
    StructuredTokenFlow,
    build_sa_cfm_24d,
    build_sa_cfm_128d,
    default_24d_token_slices,
    default_128d_token_slices,
    reverse_integrate_ode,
)

__all__ = [
    "Medformer",
    "LaBraMFrozenMIL",
    "CBraModFrozenMIL",
    "build_eeg_baseline",
    "StructuredTokenFlow",
    "build_sa_cfm_128d",
    "build_sa_cfm_24d",
    "default_128d_token_slices",
    "default_24d_token_slices",
    "OTCFMLoss",
    "reverse_integrate_ode",
]
