from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd

from petctdetection.evaluation.matching import greedy_match_predictions_to_gt


def aggregate_froc_points(
    all_scores: np.ndarray,
    all_is_tp: np.ndarray,
    n_scans: int,
    n_gt_total: int,
) -> pd.DataFrame:
    if n_gt_total == 0 or n_scans == 0:
        return pd.DataFrame(columns=["fp_per_scan", "sensitivity", "threshold"])

    order = np.argsort(-all_scores)
    scores_sorted = all_scores[order]
    tp_sorted = all_is_tp[order]

    tp_cum = np.cumsum(tp_sorted)
    fp_cum = np.cumsum(~tp_sorted)

    fp_per_scan = fp_cum.astype(np.float64) / n_scans
    sensitivity = tp_cum.astype(np.float64) / n_gt_total

    return pd.DataFrame(
        {
            "threshold": scores_sorted,
            "fp_per_scan": fp_per_scan,
            "sensitivity": sensitivity,
            "tp": tp_cum,
            "fp": fp_cum,
            "num_gt": n_gt_total,
            "num_scans": n_scans,
        }
    )


def sensitivity_at_fp_per_scan(froc_df: pd.DataFrame, target_fp: float) -> float:
    if froc_df.empty:
        return 0.0
    idx = np.searchsorted(froc_df["fp_per_scan"].values, target_fp, side="left")
    if idx >= len(froc_df):
        return float(froc_df["sensitivity"].iloc[-1])
    return float(froc_df["sensitivity"].iloc[idx])


def summarize_froc_at_fixed_fp(
    froc_df: pd.DataFrame,
    fixed_fp: Iterable[float],
) -> pd.DataFrame:
    rows = []
    for fp in fixed_fp:
        rows.append({"fp_per_scan": fp, "sensitivity": sensitivity_at_fp_per_scan(froc_df, fp)})
    return pd.DataFrame(rows)


def collect_scan_froc_predictions(
    scan_predictions: list[tuple[np.ndarray, np.ndarray]],
    scan_gts: list[np.ndarray],
    iou_threshold: float,
) -> tuple[np.ndarray, np.ndarray, int]:
    all_scores = []
    all_is_tp = []
    n_gt = 0

    for (pred_boxes, pred_scores), gt_boxes in zip(scan_predictions, scan_gts):
        n_gt += len(gt_boxes)
        is_tp, _, _ = greedy_match_predictions_to_gt(
            pred_boxes, pred_scores, gt_boxes, iou_threshold
        )
        all_scores.extend(pred_scores.tolist())
        all_is_tp.extend(is_tp.tolist())

    return (
        np.asarray(all_scores, dtype=np.float32),
        np.asarray(all_is_tp, dtype=bool),
        n_gt,
    )
