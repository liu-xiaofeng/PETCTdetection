from __future__ import annotations

import numpy as np

from petctdetection.evaluation.matching import greedy_match_predictions_to_gt


def compute_average_precision(
    all_scores: np.ndarray,
    all_is_tp: np.ndarray,
    n_gt: int,
) -> float:
    if n_gt == 0:
        return 0.0
    if len(all_scores) == 0:
        return 0.0

    order = np.argsort(-all_scores)
    scores_sorted = all_scores[order]
    tp_sorted = all_is_tp[order].astype(np.float64)

    tp_cum = np.cumsum(tp_sorted)
    fp_cum = np.cumsum(1.0 - tp_sorted)
    precision = tp_cum / np.maximum(tp_cum + fp_cum, 1e-12)
    recall = tp_cum / n_gt

    # AP via interpolated precision envelope
    mrec = np.concatenate(([0.0], recall, [1.0]))
    mpre = np.concatenate(([0.0], precision, [0.0]))
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    ap = float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))
    return ap


def evaluate_ap_per_scan(
    scan_predictions: list[tuple[np.ndarray, np.ndarray]],
    scan_gts: list[np.ndarray],
    iou_threshold: float,
) -> float:
    all_scores = []
    all_is_tp = []
    n_gt = sum(len(g) for g in scan_gts)

    for (pred_boxes, pred_scores), gt_boxes in zip(scan_predictions, scan_gts):
        is_tp, _, _ = greedy_match_predictions_to_gt(
            pred_boxes, pred_scores, gt_boxes, iou_threshold
        )
        all_scores.extend(pred_scores.tolist())
        all_is_tp.extend(is_tp.tolist())

    return compute_average_precision(
        np.asarray(all_scores, dtype=np.float64),
        np.asarray(all_is_tp, dtype=bool),
        n_gt,
    )
