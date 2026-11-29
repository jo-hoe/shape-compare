"""Set-relative distance normalization and combination.

EFD and Hu distances have very different natural magnitudes, so a weighted sum of
the raw values is meaningless. We normalize each distance array to ``[0, 1]``
across the candidate set using a robust min-max, then combine with the
configured weights. Pure functions, trivially unit-tested.
"""

from __future__ import annotations

import numpy as np

# Upper percentile for robust min-max: clips the worst outlier candidates so
# one unusually bad shape can't compress the rest of the range.
_HIGH_PCT = 95.0

# How many candidates to clip at the low end (best-distance side).  A fixed
# percentage like 5 % breaks for large candidate sets (5 % of 4000 = 200
# candidates all forced to score 1.0).  Clipping a fixed *count* instead keeps
# exactly ~2 candidates excluded regardless of set size.
_LOW_CLIP_COUNT = 2


def normalize_distances(distances: np.ndarray) -> np.ndarray:
    """Scale a distance array to ``[0, 1]`` via a robust (percentile) min-max.

    The lower bound clips ``_LOW_CLIP_COUNT`` candidates (adaptive percentile)
    so a single perfect self-match or near-duplicate never collapses the range
    for the rest of the set.  The upper bound clips the top ``_HIGH_PCT``
    percentile to prevent one unusually distant outlier from compressing
    everything else.

    A degenerate array (all equal, or a single element) maps to all zeros, i.e.
    "no information to discriminate on", which is the neutral choice.
    """
    values = np.asarray(distances, dtype=np.float64)
    n = values.size
    if n < 2:
        return np.zeros_like(values)
    low_pct = min(5.0, _LOW_CLIP_COUNT / n * 100.0)
    lo = float(np.percentile(values, low_pct))
    hi = float(np.percentile(values, _HIGH_PCT))
    if hi <= lo:
        return np.zeros_like(values)
    return np.clip((values - lo) / (hi - lo), 0.0, 1.0)


def combine_distances(
    efd_norm: np.ndarray, hu_norm: np.ndarray, w_efd: float, w_hu: float
) -> np.ndarray:
    """Weighted mean of two normalized distance arrays (weights renormalized)."""
    total_weight = w_efd + w_hu
    if total_weight == 0.0:
        raise ValueError("at least one of w_efd, w_hu must be non-zero")
    combined: np.ndarray = (w_efd * efd_norm + w_hu * hu_norm) / total_weight
    return combined
