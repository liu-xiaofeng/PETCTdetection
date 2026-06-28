#!/usr/bin/env python3
"""Create subject-independent train/val/test splits (700/114/200) from manifest."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from petctdetection.data.manifest import infer_has_lesion, load_manifest


def write_split(path: Path, case_ids: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(case_ids) + "\n", encoding="utf-8")


def create_splits(
    manifest_path: Path,
    out_dir: Path,
    train_size: int = 700,
    val_size: int = 114,
    test_size: int = 200,
    random_state: int = 42,
) -> None:
    df = load_manifest(manifest_path)
    n = len(df)
    expected = train_size + val_size + test_size
    if n != expected:
        raise ValueError(f"Manifest has {n} cases; expected {expected} for paper split.")

    case_ids = df["case_id"].astype(str).tolist()
    has_lesion = infer_has_lesion(df).values

    if "has_lesion" not in df.columns:
        raise ValueError(
            "Manifest must include has_lesion column for stratified splitting. "
            "Set 1 if any annotated lesion exists, else 0."
        )

    train_idx, temp_idx = train_test_split(
        range(n),
        test_size=val_size + test_size,
        random_state=random_state,
        stratify=has_lesion,
    )
    val_idx, test_idx = train_test_split(
        temp_idx,
        test_size=test_size,
        random_state=random_state,
        stratify=has_lesion[temp_idx],
    )

    train_ids = [case_ids[i] for i in train_idx]
    val_ids = [case_ids[i] for i in val_idx]
    test_ids = [case_ids[i] for i in test_idx]

    write_split(out_dir / "train.txt", train_ids)
    write_split(out_dir / "val.txt", val_ids)
    write_split(out_dir / "test.txt", test_ids)

    print(f"Wrote splits to {out_dir}")
    print(f"  train: {len(train_ids)} | val: {len(val_ids)} | test: {len(test_ids)}")
    print(
        f"  lesion-positive rate: train={has_lesion[train_idx].mean():.3f} "
        f"val={has_lesion[val_idx].mean():.3f} test={has_lesion[test_idx].mean():.3f}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Create paper-aligned dataset splits.")
    parser.add_argument("--manifest", required=True, type=Path, help="Path to manifest.csv")
    parser.add_argument("--out", required=True, type=Path, help="Output directory for split txt files")
    parser.add_argument("--train-size", type=int, default=700)
    parser.add_argument("--val-size", type=int, default=114)
    parser.add_argument("--test-size", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    create_splits(
        args.manifest,
        args.out,
        train_size=args.train_size,
        val_size=args.val_size,
        test_size=args.test_size,
        random_state=args.seed,
    )


if __name__ == "__main__":
    main()
