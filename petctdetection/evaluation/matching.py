from __future__ import annotations

import numpy as np


def iou3d(a: np.ndarray, b: np.ndarray) -> float:
    """3D IoU for boxes [x1,y1,z1,x2,y2,z2] with half-open intervals."""
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    iz1 = max(a[2], b[2])
    ix2 = min(a[3], b[3])
    iy2 = min(a[4], b[4])
    iz2 = min(a[5], b[5])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1) * max(0.0, iz2 - iz1)
    if inter <= 0:
        return 0.0
    va = max(0.0, a[3] - a[0]) * max(0.0, a[4] - a[1]) * max(0.0, a[5] - a[2])
    vb = max(0.0, b[3] - b[0]) * max(0.0, b[4] - b[1]) * max(0.0, b[5] - b[2])
    denom = va + vb - inter
    return 0.0 if denom <= 0 else inter / denom


def greedy_match_predictions_to_gt(
    pred_boxes: np.ndarray,
    pred_scores: np.ndarray,
    gt_boxes: np.ndarray,
    iou_threshold: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Greedy score-sorted matching: each GT matches at most one prediction (highest score).
    Returns is_tp (per prediction), gt_matched (per gt), matched_gt_idx (per prediction, -1 if none).
    """
    n_pred = len(pred_boxes)
    n_gt = len(gt_boxes)
    is_tp = np.zeros(n_pred, dtype=bool)
    gt_matched = np.zeros(n_gt, dtype=bool)
    matched_gt_idx = np.full(n_pred, -1, dtype=np.int64)

    if n_pred == 0 or n_gt == 0:
        return is_tp, gt_matched, matched_gt_idx

    order = np.argsort(-pred_scores)
    for pi in order:
        best_iou = 0.0
        best_gi = -1
        for gi in range(n_gt):
            if gt_matched[gi]:
                continue
            iou = iou3d(pred_boxes[pi], gt_boxes[gi])
            if iou > best_iou:
                best_iou = iou
                best_gi = gi
        if best_gi >= 0 and best_iou >= iou_threshold:
            is_tp[pi] = True
            gt_matched[best_gi] = True
            matched_gt_idx[pi] = best_gi
    return is_tp, gt_matched, matched_gt_idx
