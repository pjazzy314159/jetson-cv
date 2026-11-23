"""Dwell-time metrics: MAE / RMSE / start-end timing errors.

Requires persistent vehicle identity + timestamp ground truth. Censored
sequences (missing entry/exit) are counted and EXCLUDED — never imputed.
Golden: errors [1,2,3] -> MAE 2.0, RMSE ~= 2.1602.
"""

from __future__ import annotations

import math


def filter_valid(pairs):
    """pairs: [(pred_seconds, gt_seconds_or_None)]. Returns (valid, censored)."""
    valid = [(p, g) for p, g in pairs if g is not None]
    return valid, len(pairs) - len(valid)


def mae(errors):
    if not errors:
        raise ValueError("no valid dwell samples: metric NOT AVAILABLE")
    return sum(abs(e) for e in errors) / len(errors)


def rmse(errors):
    if not errors:
        raise ValueError("no valid dwell samples: metric NOT AVAILABLE")
    return math.sqrt(sum(e * e for e in errors) / len(errors))


def dwell_summary(pairs):
    """pairs: [(pred_seconds, gt_seconds_or_None)]."""
    valid, censored = filter_valid(pairs)
    if not valid:
        raise ValueError("no valid dwell samples: metric NOT AVAILABLE")
    errors = [p - g for p, g in valid]
    start_end = {"note": "start/end decomposition requires event-boundary labels"}
    return {
        "n_valid": len(valid),
        "n_censored_excluded": censored,
        "mae_seconds": mae(errors),
        "rmse_seconds": rmse(errors),
        "event_boundaries": start_end,
    }
