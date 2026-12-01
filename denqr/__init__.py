"""DeNQR: Site-Deconfounded Conditional Neural Quantile Regression for EEG Normative Modeling."""

from denqr.config import load_config
from denqr.features import (
    BANDS,
    CHANNELS_17,
    REGIONS,
    extract_neurophys128,
    extract_psd68,
    extract_wpli60,
)
from denqr.normative import (
    ConditionalDiagonalPotential,
    DeNQRModel,
    FrozenQuantileMap,
    PICNNPotential,
    apply_site_offsets,
    conformal_p,
    conformal_threshold,
    empirical_crps,
    fit_site_offsets,
)
from denqr.classifier import (
    BranchALR,
    BranchBLDA,
    WindowMIL,
    compute_classification_metrics,
    fuse_three_branches,
    train_window_mil,
)
from denqr.subtyping import (
    assign_locked_centroids,
    fit_apply_residualization,
    run_oof_consensus_subtyping,
)
from denqr.stats import (
    benjamini_hochberg,
    cohens_d,
    freedman_lane_ancova,
    hc3_ols_group_effect,
    hedges_g,
    sign_flip_permutation_p,
)

__version__ = "1.0.0"

__all__ = [
    "BANDS",
    "CHANNELS_17",
    "REGIONS",
    "load_config",
    "extract_psd68",
    "extract_wpli60",
    "extract_neurophys128",
    "PICNNPotential",
    "ConditionalDiagonalPotential",
    "FrozenQuantileMap",
    "DeNQRModel",
    "fit_site_offsets",
    "apply_site_offsets",
    "conformal_threshold",
    "conformal_p",
    "empirical_crps",
    "BranchALR",
    "BranchBLDA",
    "WindowMIL",
    "train_window_mil",
    "fuse_three_branches",
    "compute_classification_metrics",
    "fit_apply_residualization",
    "run_oof_consensus_subtyping",
    "assign_locked_centroids",
    "sign_flip_permutation_p",
    "benjamini_hochberg",
    "freedman_lane_ancova",
    "hc3_ols_group_effect",
    "cohens_d",
    "hedges_g",
]
