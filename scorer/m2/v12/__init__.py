"""Clean, self-contained v1.2.0 training & feature-extraction modules.

Modules are intentionally free of top-level JAX imports so CPU data workers remain
fork-safe, and contain zero machine-specific or sealed-split paths.
"""

from .selector_features import (
    ABLATION_BLOCKS,
    ALL_BASE_FEATURE_NAMES,
    BASE_FEATURE_INDEX,
    BM_FEATURE_NAMES,
    DP_FEATURE_NAMES,
    M2_FEATURE_NAMES,
    SYM_FEATURE_NAMES,
    build_candidate_feature_matrix,
    extract_piece_base_features,
    get_schema_feature_names,
)

__all__ = [
    "ABLATION_BLOCKS",
    "ALL_BASE_FEATURE_NAMES",
    "BASE_FEATURE_INDEX",
    "BM_FEATURE_NAMES",
    "DP_FEATURE_NAMES",
    "M2_FEATURE_NAMES",
    "SYM_FEATURE_NAMES",
    "build_candidate_feature_matrix",
    "extract_piece_base_features",
    "get_schema_feature_names",
]
