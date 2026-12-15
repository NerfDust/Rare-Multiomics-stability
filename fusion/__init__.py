"""Adaptive feature fusion: attention and gating over several feature sources.

Read in this order:

    README.md       the formulation, numbered equations, shapes and gradients
    functional.py   equations (3) and (6) as plain functions
    modules.py      the fusion modules and a classifier wrapper
    toy.py          synthetic task with per-sample unreliable sources
    demo.py         python -m fusion.demo
"""

from .functional import attention_pool, full_mask, masked_softmax
from .modules import (
    FUSION_KINDS,
    AdaptiveFusion,
    ConcatFusion,
    FusionClassifier,
    FusionOutput,
    ModalityProjector,
    WeightedSumFusion,
    build_fusion,
)

__all__ = [
    "FUSION_KINDS",
    "AdaptiveFusion",
    "ConcatFusion",
    "FusionClassifier",
    "FusionOutput",
    "ModalityProjector",
    "WeightedSumFusion",
    "attention_pool",
    "build_fusion",
    "full_mask",
    "masked_softmax",
]
