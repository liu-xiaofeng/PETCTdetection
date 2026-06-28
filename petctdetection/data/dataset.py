from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from monai.data import Dataset

from petctdetection.data.manifest import (
    filter_manifest_by_split,
    load_manifest,
    read_split_ids,
)


def build_case_dict(row, data_root: str | Path, cfg: dict[str, Any]) -> dict[str, str]:
    root = Path(data_root)
    image_keys = cfg.get("image_keys", ["pet", "ct"])
    item: dict[str, str] = {"case_id": str(row["case_id"])}
    key_map = {"pet": "pet_path", "ct": "ct_path"}
    for key in image_keys:
        item[key] = str(root / row[key_map[key]])
    item["seg"] = str(root / row["seg_path"])
    return item


def detection_collate(batch):
    if batch and isinstance(batch[0], list):
        batch = [item[0] if isinstance(item, list) else item for item in batch]
    keys = batch[0].keys()
    collated = {}
    for key in keys:
        if key == "image":
            collated[key] = torch.stack([d[key] for d in batch], dim=0)
        else:
            collated[key] = [d[key] for d in batch]
    return collated


def make_dataset(
    manifest_path: str | Path,
    split_file: str | Path,
    data_root: str | Path,
    transforms,
    cfg: dict[str, Any],
) -> Dataset:
    manifest = load_manifest(manifest_path)
    split_ids = read_split_ids(split_file)
    subset = filter_manifest_by_split(manifest, split_ids)
    data_list = [build_case_dict(row, data_root, cfg) for _, row in subset.iterrows()]
    return Dataset(data=data_list, transform=transforms)
