#!/usr/bin/env python3
"""K-means clustering of training GT bounding-box sizes -> 3 anchor shapes."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import find_objects, label
from sklearn.cluster import KMeans
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from petctdetection.data.manifest import filter_manifest_by_split, load_manifest, read_split_ids


def bbox_dims_from_seg(seg_path: str, min_vol: int) -> list[tuple[float, float, float]]:
    import nibabel as nib

    arr = nib.load(seg_path).get_fdata()
    if arr.ndim == 4:
        arr = arr[..., 0]
    lbl, n = label(arr > 0)
    dims = []
    if n == 0:
        return dims
    for sl in find_objects(lbl):
        if sl is None:
            continue
        vol = int((lbl[sl] > 0).sum())
        if vol < min_vol:
            continue
        y, x, z = sl
        w = float(x.stop - x.start)
        h = float(y.stop - y.start)
        d = float(z.stop - z.start)
        dims.append((w, h, d))
    return dims


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute k-means anchor shapes from training GT.")
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--split", required=True, type=Path, help="train.txt case_id list")
    parser.add_argument("--out", default=Path("configs/anchors.json"), type=Path)
    parser.add_argument("--n-clusters", type=int, default=3)
    parser.add_argument("--min-vol", type=int, default=3)
    parser.add_argument("--volume-shape", nargs=3, type=int, default=[400, 400, 200])
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    manifest = load_manifest(args.manifest)
    split_ids = read_split_ids(args.split)
    subset = filter_manifest_by_split(manifest, split_ids)

    all_dims: list[tuple[float, float, float]] = []
    for _, row in tqdm(subset.iterrows(), total=len(subset), desc="scanning GT"):
        seg_path = args.data_root / row["seg_path"]
        all_dims.extend(bbox_dims_from_seg(str(seg_path), args.min_vol))

    if len(all_dims) < args.n_clusters:
        raise RuntimeError(f"Found {len(all_dims)} lesions; need at least {args.n_clusters} for k-means.")

    X = np.asarray(all_dims, dtype=np.float64)
    kmeans = KMeans(n_clusters=args.n_clusters, random_state=args.seed, n_init=10)
    labels = kmeans.fit_predict(X)
    centers = kmeans.cluster_centers_
    order = np.argsort(centers[:, 0] * centers[:, 1] * centers[:, 2])
    centers_sorted = centers[order]

    anchor_shapes = [[float(c[0]), float(c[1]), float(c[2])] for c in centers_sorted]
    payload = {
        "description": "K-means anchor shapes (w, h, d) from training GT bounding boxes.",
        "n_clusters": args.n_clusters,
        "n_lesions": len(all_dims),
        "anchor_shapes": anchor_shapes,
        "cluster_counts": [int((labels == i).sum()) for i in order],
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"Wrote {args.out}")
    for i, shape in enumerate(anchor_shapes):
        print(f"  cluster {i}: {shape}")


if __name__ == "__main__":
    main()
