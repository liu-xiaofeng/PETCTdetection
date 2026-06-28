#!/usr/bin/env python3
"""Evaluate Average Precision at IoU 0.1, 0.25, 0.5."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from petctdetection.config import load_config, resolve_path
from petctdetection.evaluation.ap import evaluate_ap_per_scan
from petctdetection.evaluation.inference import run_detector_on_dataset


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute AP on test split.")
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--splits", default=Path("splits"), type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--out", default=Path("outputs/ap_results.json"), type=Path)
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
        mode="ap",
    )

    ap_cfg = cfg["evaluation"]["ap"]
    results = {}
    for thr in ap_cfg["iou_thresholds"]:
        ap = evaluate_ap_per_scan(preds, gts, iou_threshold=thr)
        key = f"AP@{thr:.2f}"
        results[key] = ap
        print(f"{key}: {ap:.4f}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
