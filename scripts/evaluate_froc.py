#!/usr/bin/env python3
"""FROC evaluation on the 200-case test set (IoU>=0.25, no score threshold)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from petctdetection.config import load_config, resolve_path
from petctdetection.evaluation.froc import (
    aggregate_froc_points,
    collect_scan_froc_predictions,
    summarize_froc_at_fixed_fp,
)
from petctdetection.evaluation.inference import run_detector_on_dataset


def main() -> None:
    parser = argparse.ArgumentParser(description="FROC evaluation on test split.")
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--splits", default=Path("splits"), type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--out-dir", default=Path("outputs/froc"), type=Path)
    parser.add_argument("--tag", default="", help="Optional label prefix for outputs")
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

    froc_cfg = cfg["evaluation"]["froc"]
    scores, is_tp, n_gt = collect_scan_froc_predictions(
        preds, gts, iou_threshold=froc_cfg["iou_threshold"]
    )
    n_scans = len(preds)

    froc_df = aggregate_froc_points(scores, is_tp, n_scans=n_scans, n_gt_total=n_gt)
    summary_df = summarize_froc_at_fixed_fp(froc_df, froc_cfg["fixed_fp_per_scan"])

    args.out_dir.mkdir(parents=True, exist_ok=True)
    prefix = f"{args.tag}_" if args.tag else ""
    froc_csv = args.out_dir / f"{prefix}froc_points.csv"
    summary_csv = args.out_dir / f"{prefix}froc_summary_fixed_fp.csv"
    froc_df.to_csv(froc_csv, index=False)
    summary_df.to_csv(summary_csv, index=False)

    print(f"GT lesions (vol>={cfg['data']['min_lesion_volume']}): {n_gt}")
    print(f"Scans: {n_scans}")
    for _, row in summary_df.iterrows():
        print(f"  sensitivity @ {row['fp_per_scan']:.1f} FP/scan: {row['sensitivity']:.4f}")

    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot(froc_df["fp_per_scan"], froc_df["sensitivity"], linewidth=2)
    ax.set_xlabel("False positives per scan")
    ax.set_ylabel("Sensitivity")
    ax.set_title(f"FROC (IoU={froc_cfg['iou_threshold']})")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    plot_path = args.out_dir / f"{prefix}froc_plot.png"
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)

    print(f"Saved {froc_csv}, {summary_csv}, {plot_path}")


if __name__ == "__main__":
    main()
