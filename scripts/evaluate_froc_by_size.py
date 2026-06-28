#!/usr/bin/env python3
"""Size-stratified FROC (KMeans on GT bbox dimensions, 3 clusters)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.cluster import KMeans

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from petctdetection.config import load_config, resolve_path
from petctdetection.evaluation.froc import aggregate_froc_points
from petctdetection.evaluation.inference import run_detector_on_dataset
from petctdetection.evaluation.matching import greedy_match_predictions_to_gt


def cluster_gt_boxes(
    scan_gts: list[np.ndarray],
    n_clusters: int,
    seed: int,
) -> tuple[list[np.ndarray], dict[int, str], np.ndarray]:
    dims_all = []
    for gt in scan_gts:
        for box in gt:
            dims_all.append([box[3] - box[0], box[4] - box[1], box[5] - box[2]])
    if len(dims_all) < n_clusters:
        raise RuntimeError(f"Not enough GT lesions ({len(dims_all)}) for {n_clusters} clusters.")

    X = np.asarray(dims_all, dtype=np.float64)
    kmeans = KMeans(n_clusters=n_clusters, random_state=seed, n_init=10)
    labels = kmeans.fit_predict(X)
    centers = kmeans.cluster_centers_
    order = np.argsort(centers[:, 0] * centers[:, 1] * centers[:, 2])
    remap = {int(old): int(new) for new, old in enumerate(order)}
    centers_sorted = centers[order]

    names = ["small", "medium", "large"]
    name_map = {i: names[i] if i < len(names) else f"cluster_{i}" for i in range(n_clusters)}

    per_scan_clusters: list[np.ndarray] = []
    idx = 0
    for gt in scan_gts:
        labs = [remap[int(labels[idx + j])] for j in range(len(gt))]
        per_scan_clusters.append(np.asarray(labs, dtype=np.int64))
        idx += len(gt)

    return per_scan_clusters, name_map, centers_sorted


def main() -> None:
    parser = argparse.ArgumentParser(description="Size-stratified FROC on test set.")
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--splits", default=Path("splits"), type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--out-dir", default=Path("outputs/froc_by_size"), type=Path)
    args = parser.parse_args()

    cfg = load_config(args.config)
    cfg["_repo_root"] = str(ROOT)
    cfg["model"]["anchors_file"] = str(resolve_path(cfg["model"]["anchors_file"], ROOT))

    preds, gts, _ = run_detector_on_dataset(
        cfg,
        args.manifest,
        args.data_root,
        args.splits / "test.txt",
        args.checkpoint,
        mode="froc",
    )

    n_clusters = cfg["evaluation"]["size_clusters"]
    gt_clusters, name_map, centers = cluster_gt_boxes(gts, n_clusters, cfg.get("seed", 42))
    iou_thr = cfg["evaluation"]["froc"]["iou_threshold"]
    n_scans = len(preds)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, n_clusters, figsize=(6 * n_clusters, 5), sharey=True)
    if n_clusters == 1:
        axes = [axes]

    for cid in range(n_clusters):
        all_scores: list[float] = []
        all_is_tp: list[bool] = []
        n_gt_cluster = sum(int((c == cid).sum()) for c in gt_clusters)

        for scan_idx, ((pred_boxes, pred_scores), gt_boxes) in enumerate(zip(preds, gts)):
            if len(pred_boxes) == 0:
                continue
            clusters_case = gt_clusters[scan_idx]
            is_tp, _, matched_idx = greedy_match_predictions_to_gt(
                pred_boxes, pred_scores, gt_boxes, iou_thr
            )
            for pi, score in enumerate(pred_scores):
                if is_tp[pi]:
                    gi = int(matched_idx[pi])
                    if gi >= 0 and clusters_case[gi] == cid:
                        all_scores.append(float(score))
                        all_is_tp.append(True)
                else:
                    all_scores.append(float(score))
                    all_is_tp.append(False)

        scores_np = np.asarray(all_scores, dtype=np.float32)
        is_tp_np = np.asarray(all_is_tp, dtype=bool)
        froc_df = aggregate_froc_points(scores_np, is_tp_np, n_scans=n_scans, n_gt_total=n_gt_cluster)
        froc_df.to_csv(args.out_dir / f"froc_{name_map[cid]}.csv", index=False)

        c = centers[cid]
        axes[cid].plot(froc_df["fp_per_scan"], froc_df["sensitivity"], linewidth=2)
        axes[cid].set_title(
            f"{name_map[cid].title()}\nGT={n_gt_cluster}, center=({c[0]:.1f},{c[1]:.1f},{c[2]:.1f})"
        )
        axes[cid].set_xlabel("FP / scan")
        if cid == 0:
            axes[cid].set_ylabel("Sensitivity")
        axes[cid].grid(True, alpha=0.3)

    fig.suptitle(f"Size-stratified FROC (IoU={iou_thr})", y=1.02)
    fig.tight_layout()
    plot_path = args.out_dir / "froc_by_size.png"
    fig.savefig(plot_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved size-stratified FROC to {args.out_dir}")


if __name__ == "__main__":
    main()
