#!/usr/bin/env python3
"""Create symlinked AutoPET layout with anonymized filenames for training."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def materialize(
    data_root: Path,
    mapping_csv: Path,
    out_root: Path,
    overwrite: bool = False,
) -> None:
    mapping = pd.read_csv(mapping_csv)
    required = {
        "case_id",
        "original_pet_path",
        "original_ct_path",
        "original_seg_path",
    }
    if required - set(mapping.columns):
        raise ValueError(f"Mapping CSV missing columns: {required - set(mapping.columns)}")

    images_out = out_root / "imagesTr"
    labels_out = out_root / "labelsTr"
    images_out.mkdir(parents=True, exist_ok=True)
    labels_out.mkdir(parents=True, exist_ok=True)

    for _, row in mapping.iterrows():
        links = [
            (images_out / f"{row['case_id']}_0001.nii.gz", data_root / row["original_pet_path"]),
            (images_out / f"{row['case_id']}_0000.nii.gz", data_root / row["original_ct_path"]),
            (labels_out / f"{row['case_id']}.nii.gz", data_root / row["original_seg_path"]),
        ]
        for dst, src in links:
            if not src.exists():
                raise FileNotFoundError(f"Missing source file: {src}")
            if dst.exists() or dst.is_symlink():
                if overwrite:
                    dst.unlink()
                else:
                    continue
            dst.symlink_to(src.resolve())

    print(f"Materialized {len(mapping)} cases under {out_root}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Symlink AutoPET data to anonymized paths.")
    parser.add_argument("--data-root", required=True, type=Path, help="Original AutoPET root")
    parser.add_argument("--mapping", default=Path("data/filename_map.csv"), type=Path)
    parser.add_argument("--out-root", required=True, type=Path, help="Output root with anonymized names")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    materialize(args.data_root, args.mapping, args.out_root, overwrite=args.overwrite)


if __name__ == "__main__":
    main()
