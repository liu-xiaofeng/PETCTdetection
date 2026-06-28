#!/usr/bin/env python3
"""
Build an anonymized manifest.csv from a local AutoPET-style directory layout.

The public manifest uses anonymized relative paths only:
  imagesTr/case_0001_0001.nii.gz  (PET)
  imagesTr/case_0001_0000.nii.gz  (CT)
  labelsTr/case_0001.nii.gz       (SEG)

Original AutoPET filenames (which may contain study identifiers) are written
only to a local mapping file (gitignored by default). Use
scripts/materialize_anonymized_paths.py to create symlinks before training.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def case_has_lesion(seg_path: Path) -> int:
    try:
        import nibabel as nib
        from scipy.ndimage import label
    except ImportError as exc:
        raise ImportError("nibabel and scipy are required for --scan-lesions") from exc

    arr = nib.load(str(seg_path)).get_fdata()
    if arr.ndim == 4:
        arr = arr[..., 0]
    _, n = label(arr > 0)
    return int(n > 0)


def discover_cases(data_root: Path, scan_lesions: bool) -> tuple[pd.DataFrame, pd.DataFrame]:
    images = data_root / "imagesTr"
    labels = data_root / "labelsTr"
    if not images.is_dir() or not labels.is_dir():
        raise FileNotFoundError(f"Expected imagesTr/ and labelsTr/ under {data_root}")

    pet_files = sorted(images.glob("*_0001.nii.gz"))
    manifest_rows = []
    mapping_rows = []
    for i, pet in enumerate(pet_files):
        stem = pet.name.replace("_0001.nii.gz", "")
        ct = images / f"{stem}_0000.nii.gz"
        seg = labels / f"{stem}.nii.gz"
        if not ct.exists() or not seg.exists():
            continue

        case_id = f"case_{i:04d}"
        has_lesion = case_has_lesion(seg) if scan_lesions else -1
        manifest_rows.append(
            {
                "case_id": case_id,
                "pet_path": f"imagesTr/{case_id}_0001.nii.gz",
                "ct_path": f"imagesTr/{case_id}_0000.nii.gz",
                "seg_path": f"labelsTr/{case_id}.nii.gz",
                "has_lesion": has_lesion,
            }
        )
        mapping_rows.append(
            {
                "case_id": case_id,
                "original_stem": stem,
                "original_pet_path": str(Path("imagesTr") / pet.name),
                "original_ct_path": str(Path("imagesTr") / ct.name),
                "original_seg_path": str(Path("labelsTr") / seg.name),
            }
        )

    if not manifest_rows:
        raise RuntimeError("No complete PET/CT/SEG triplets found.")
    return pd.DataFrame(manifest_rows), pd.DataFrame(mapping_rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build anonymized manifest.csv for AutoPET.")
    parser.add_argument("--data-root", required=True, type=Path, help="Original AutoPET root")
    parser.add_argument("--out", default=Path("data/manifest.csv"), type=Path)
    parser.add_argument(
        "--mapping-out",
        default=Path("data/filename_map.csv"),
        type=Path,
        help="Local-only map from case_id to original filenames (gitignored).",
    )
    parser.add_argument(
        "--scan-lesions",
        action="store_true",
        help="Scan SEG files to populate has_lesion (slow but needed for stratified splits).",
    )
    args = parser.parse_args()

    manifest_df, mapping_df = discover_cases(args.data_root, scan_lesions=args.scan_lesions)
    if not args.scan_lesions:
        manifest_df["has_lesion"] = 0
        print("Warning: has_lesion set to 0 for all rows. Re-run with --scan-lesions before create_splits.")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    manifest_df.to_csv(args.out, index=False)
    args.mapping_out.parent.mkdir(parents=True, exist_ok=True)
    mapping_df.to_csv(args.mapping_out, index=False)

    print(f"Wrote {len(manifest_df)} anonymized cases to {args.out}")
    print(f"Wrote local filename map to {args.mapping_out} (do not publish this file)")
    print("Next: python scripts/materialize_anonymized_paths.py ...")


if __name__ == "__main__":
    main()
