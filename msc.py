"""Mean-Surplus Crossing (MSC): a score-only rule for adaptive context selection.

MSC sets a query-specific cutoff from the ranked similarity scores of the initial candidate pool.
It has two stages (Algorithm 1 in the paper):

1. Mean-crossing initialization. k0 is the last rank whose score is at least the pool mean.
2. Balanced extension. The cutoff moves down the ranking while the cumulative below-mean deficit
   of the added candidates stays within the mean-surplus budget, i.e. the sum of positive score
   deviations from the mean divided by the pool size. The scan stops at the first violation.

Only NumPy is required.
"""
import numpy as np

TOLERANCE = 1e-12  # guards the budget comparison against floating-point rounding


def msc_cutoff(scores, tolerance=TOLERANCE):
    """Return the number of candidates to retain for one query.

    Parameters
    ----------
    scores : 1-D array of similarity scores, sorted in descending order (the initial pool).
    tolerance : small constant added to the budget in the comparison.

    Returns
    -------
    int, the cutoff k* (the top k* candidates are retained).
    """
    s = np.asarray(scores, dtype=np.float64)
    if s.ndim != 1 or s.size == 0:
        raise ValueError("scores must be a non-empty 1-D array")
    if not np.all(np.isfinite(s)):
        raise ValueError("scores must be finite")
    if np.any(np.diff(s) > 0):
        raise ValueError("scores must be sorted in descending order")

    n = s.size
    mean = float(np.mean(s))
    above = np.flatnonzero(s >= mean)
    k0 = int(above[-1] + 1)                                   # mean-crossing initialization
    budget = float(np.sum(s[above] - mean) / n)               # mean-surplus budget

    k, deficit = k0, 0.0
    for i in range(k0, n):                                    # balanced extension
        deficit += mean - s[i]
        if deficit <= budget + tolerance:
            k = i + 1
        else:
            break
    return k


def msc_cutoffs(score_matrix, tolerance=TOLERANCE):
    """Apply msc_cutoff to every row of a (queries x pool size) score matrix."""
    return np.array([msc_cutoff(row, tolerance) for row in np.asarray(score_matrix)], dtype=np.int64)


if __name__ == "__main__":
    example = [0.82, 0.80, 0.79, 0.71, 0.70, 0.69, 0.66, 0.65, 0.64, 0.60]
    print("cutoff:", msc_cutoff(example))
