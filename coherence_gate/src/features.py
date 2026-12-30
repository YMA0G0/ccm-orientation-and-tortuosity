"""Per-image covariates: LD, T, n_components, total_length (PREREG "Covariates").

No labels / clinical data are used here.
"""
from __future__ import annotations

import numpy as np

from .spline_metrics import aggregate_segment_metrics, compute_segment_metrics


def compute_image_covariates(
    segments: list[dict],
    H: int,
    W: int,
    n_components: int,
    s_per_point: float = 4.0,
    tortuosity_min_segment_length: float = 20.0,
) -> dict[str, float | int]:
    """Compute per-image covariates from raw skeleton segments and retained component count.

    - LD: sum of 8-connected pixel path lengths of all skeleton segments
      (no minimum length) divided by (H * W).
    - T: length-weighted mean of spline mean absolute curvature over segments
      with path length >= tortuosity_min_segment_length (20 px), s_per_point=4.0.
    - n_components: number of retained components (spline arc length >= 20 px).
    - total_length: sum of 8-connected pixel path lengths of all skeleton segments.
    """
    total_length = float(sum(seg["length"] for seg in segments))
    area = float(H * W)
    ld = total_length / area if area > 0 else float("nan")

    long_segs = [seg for seg in segments if seg["length"] >= tortuosity_min_segment_length]
    if long_segs:
        seg_metrics = [
            compute_segment_metrics(seg, s_per_point=s_per_point) for seg in long_segs
        ]
        agg = aggregate_segment_metrics(seg_metrics)
        tortuosity = float(agg["mean_abs_curvature"])
    else:
        tortuosity = float("nan")

    return {
        "LD": ld,
        "T": tortuosity,
        "n_components": int(n_components),
        "total_length": total_length,
    }
