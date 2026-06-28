from __future__ import annotations

from pathlib import Path

import pandas as pd


def read_split_ids(split_file: str | Path) -> list[str]:
    path = Path(split_file)
    if not path.exists():
        raise FileNotFoundError(f"Split file not found: {path}")
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def load_manifest(manifest_path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(manifest_path)
    required = {"case_id", "pet_path", "ct_path", "seg_path"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Manifest missing columns: {sorted(missing)}")
    return df


def infer_has_lesion(df: pd.DataFrame) -> pd.Series:
    if "has_lesion" in df.columns:
        return df["has_lesion"].astype(int)
    return pd.Series([0] * len(df), index=df.index)


def filter_manifest_by_split(manifest: pd.DataFrame, split_ids: list[str]) -> pd.DataFrame:
    split_set = set(split_ids)
    filtered = manifest[manifest["case_id"].astype(str).isin(split_set)].copy()
    if len(filtered) != len(split_ids):
        found = set(filtered["case_id"].astype(str))
        missing = sorted(split_set - found)
        if missing:
            raise ValueError(f"Manifest missing {len(missing)} case_id(s), e.g. {missing[:5]}")
    order = {cid: i for i, cid in enumerate(split_ids)}
    filtered["_order"] = filtered["case_id"].astype(str).map(order)
    return filtered.sort_values("_order").drop(columns="_order")
