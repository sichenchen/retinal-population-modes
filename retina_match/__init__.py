"""Cross-recording retinal mode similarity.

The public API uses posterior-weighted similarity without hard state matching
or a distance gate.  Historical Hungarian/greedy methods remain importable
from their legacy modules for reproducibility, but are not exported here.
"""

from .final_similarity import (
    BLOCKS,
    PHI_QUANTILES,
    fit_block_sigmas,
    mean_posterior_profile,
    mode_pair_contributions,
    mode_similarity_matrix,
    pairwise_similarity_table,
    prepare_recordings,
    raw_feature_blocks,
    recording_similarity,
)
from .validation import exact_identity_permutation, feature_scramble_null

__all__ = [
    "BLOCKS",
    "PHI_QUANTILES",
    "raw_feature_blocks",
    "prepare_recordings",
    "fit_block_sigmas",
    "mode_similarity_matrix",
    "recording_similarity",
    "pairwise_similarity_table",
    "mode_pair_contributions",
    "mean_posterior_profile",
    "feature_scramble_null",
    "exact_identity_permutation",
]
