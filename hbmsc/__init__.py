"""HB-MSC: Hierarchical Bayesian Multi-Scale Calibration protocol."""
from .core import (
    fit_layer1_partial_pooling,
    fit_layer2_survival_meta,
    run_layer2_loco_ppc,
    fit_layer3_jzs_attribution,
    rank_inverse_normal,
)

from .deconfsurv import DeconfSurv

__version__ = "3.0.0"
__all__ = [
    "fit_layer1_partial_pooling",
    "fit_layer2_survival_meta",
    "run_layer2_loco_ppc",
    "fit_layer3_jzs_attribution",
    "rank_inverse_normal",
    "DeconfSurv",
]
