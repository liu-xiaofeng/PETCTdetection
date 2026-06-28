from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy.ndimage import find_objects, label
from monai.transforms import (
    Compose,
    ConcatItemsd,
    DeleteItemsd,
    EnsureChannelFirstd,
    EnsureTyped,
    LoadImaged,
    MapTransform,
    Orientationd,
    RandCropByPosNegLabeld,
)


class FilterSegObjectsByVolumeD(MapTransform):
    """Remove connected components with voxel count below min_vol."""

    def __init__(self, keys, min_vol: int = 3, allow_missing_keys: bool = False):
        super().__init__(keys, allow_missing_keys)
        self.min_vol = min_vol

    def __call__(self, data):
        d = dict(data)
        for key in self.key_iterator(d):
            seg_img = d[key]
            is_tensor = isinstance(seg_img, torch.Tensor)
            arr = seg_img.squeeze(0).cpu().numpy() if is_tensor else np.squeeze(seg_img)
            labeled, n = label(arr)
            if n == 0:
                continue
            remove = []
            for i in range(1, n + 1):
                if int((labeled == i).sum()) < self.min_vol:
                    remove.append(i)
            if remove:
                arr[np.isin(labeled, remove)] = 0
            d[key] = torch.as_tensor(
                np.expand_dims(arr, 0),
                dtype=seg_img.dtype,
                device=seg_img.device if is_tensor else None,
            )
        return d


class AxialCropPadD(MapTransform):
    """Pad or crop volume to target (H, W, D) without changing in-plane resolution."""

    def __init__(self, keys, spatial_size: list[int], allow_missing_keys: bool = False):
        super().__init__(keys, allow_missing_keys)
        self.spatial_size = spatial_size

    def __call__(self, data):
        d = dict(data)
        th, tw, td = self.spatial_size
        for key in self.key_iterator(d):
            img = d[key]
            is_tensor = isinstance(img, torch.Tensor)
            arr = img.squeeze(0).cpu().numpy() if is_tensor else np.squeeze(img)
            h, w, depth = arr.shape
            out = np.zeros((th, tw, td), dtype=arr.dtype)

            hs = max(0, (h - th) // 2)
            ws = max(0, (w - tw) // 2)
            ds = max(0, (depth - td) // 2)
            he = min(h, hs + th)
            we = min(w, ws + tw)
            de = min(depth, ds + td)

            hd = max(0, (th - (he - hs)) // 2)
            wd = max(0, (tw - (we - ws)) // 2)
            dd = max(0, (td - (de - ds)) // 2)

            out[hd : hd + (he - hs), wd : wd + (we - ws), dd : dd + (de - ds)] = arr[hs:he, ws:we, ds:de]
            d[key] = torch.as_tensor(
                np.expand_dims(out, 0),
                dtype=img.dtype,
                device=img.device if is_tensor else None,
            )
        return d


class SegToBoxd(MapTransform):
    """Convert segmentation mask to tight 3D bounding boxes [x1,y1,z1,x2,y2,z2]."""

    def __init__(self, keys=("seg",)):
        super().__init__(keys)

    def __call__(self, data):
        d = dict(data)
        seg = d["seg"]
        if isinstance(seg, torch.Tensor):
            seg = seg.squeeze(0).cpu().numpy()
        lbl, n = label(seg)
        boxes = []
        if n > 0:
            for sl in find_objects(lbl):
                if sl is None:
                    continue
                y, x, z = sl
                boxes.append([x.start, y.start, z.start, x.stop, y.stop, z.stop])
        d["box"] = (
            torch.as_tensor(boxes, dtype=torch.float32)
            if boxes
            else torch.empty((0, 6), dtype=torch.float32)
        )
        d["label"] = torch.zeros(len(d["box"]), dtype=torch.long)
        return d


def load_anchor_shapes(anchors_file: str | Path) -> list[list[float]]:
    with Path(anchors_file).open("r", encoding="utf-8") as f:
        payload = json.load(f)
    return payload["anchor_shapes"]


def get_modality_keys(cfg: dict[str, Any]) -> tuple[list[str], list[str], str]:
    image_keys = list(cfg.get("image_keys", ["pet", "ct"]))
    concat_keys = list(cfg.get("concat_keys", image_keys))
    load_keys = sorted(set(image_keys + ["seg"]))
    image_name = "image" if concat_keys else image_keys[0]
    return load_keys, concat_keys, image_name


def get_train_transforms(cfg: dict[str, Any]) -> Compose:
    load_keys, concat_keys, image_name = get_modality_keys(cfg)
    volume_shape = cfg["data"]["volume_shape"]
    patch_size = cfg["data"]["train_patch_size"]
    orientation = cfg["data"]["orientation"]

    steps = [
        LoadImaged(keys=load_keys),
        EnsureChannelFirstd(keys=load_keys),
        Orientationd(keys=load_keys, axcodes=orientation),
        AxialCropPadD(keys=load_keys, spatial_size=volume_shape),
    ]
    if concat_keys:
        steps.append(ConcatItemsd(keys=concat_keys, name="image", dim=0))
    elif image_name != "image":
        steps.append(MapRenameKeyd(from_key=image_name, to_key="image"))

    steps.extend(
        [
            RandCropByPosNegLabeld(
                keys=["image", "seg"],
                label_key="seg",
                spatial_size=patch_size,
                pos=1.0,
                neg=1.0,
                num_samples=1,
            ),
            SegToBoxd(),
            EnsureTyped(keys=["image"], dtype=torch.float32),
            EnsureTyped(keys=["label"], dtype=torch.long),
            DeleteItemsd(
                keys=[k for k in load_keys if k != "image"]
                + [f"{k}_meta_dict" for k in load_keys]
            ),
        ]
    )
    return Compose(steps)


def get_val_transforms(cfg: dict[str, Any]) -> Compose:
    """Deterministic center crop for validation loss (no random patch sampling)."""
    from monai.transforms import CenterSpatialCropd

    load_keys, concat_keys, image_name = get_modality_keys(cfg)
    volume_shape = cfg["data"]["volume_shape"]
    patch_size = cfg["data"]["train_patch_size"]
    orientation = cfg["data"]["orientation"]

    steps = [
        LoadImaged(keys=load_keys),
        EnsureChannelFirstd(keys=load_keys),
        Orientationd(keys=load_keys, axcodes=orientation),
        AxialCropPadD(keys=load_keys, spatial_size=volume_shape),
    ]
    if concat_keys:
        steps.append(ConcatItemsd(keys=concat_keys, name="image", dim=0))
    elif image_name != "image":
        steps.append(MapRenameKeyd(from_key=image_name, to_key="image"))

    steps.extend(
        [
            CenterSpatialCropd(keys=["image", "seg"], roi_size=patch_size),
            SegToBoxd(),
            EnsureTyped(keys=["image"], dtype=torch.float32),
            EnsureTyped(keys=["label"], dtype=torch.long),
            DeleteItemsd(
                keys=[k for k in load_keys if k != "image"]
                + [f"{k}_meta_dict" for k in load_keys]
            ),
        ]
    )
    return Compose(steps)


def get_eval_transforms(cfg: dict[str, Any], filter_min_vol: bool = True) -> Compose:
    load_keys, concat_keys, image_name = get_modality_keys(cfg)
    volume_shape = cfg["data"]["volume_shape"]
    min_vol = cfg["data"]["min_lesion_volume"]
    orientation = cfg["data"]["orientation"]

    steps = [
        LoadImaged(keys=load_keys),
        EnsureChannelFirstd(keys=load_keys),
        Orientationd(keys=load_keys, axcodes=orientation),
        AxialCropPadD(keys=load_keys, spatial_size=volume_shape),
    ]
    if filter_min_vol:
        steps.append(FilterSegObjectsByVolumeD(keys=["seg"], min_vol=min_vol))
    if concat_keys:
        steps.append(ConcatItemsd(keys=concat_keys, name="image", dim=0))
    elif image_name != "image":
        steps.append(MapRenameKeyd(from_key=image_name, to_key="image"))

    steps.extend(
        [
            SegToBoxd(),
            EnsureTyped(keys=["image"], dtype=torch.float32),
            EnsureTyped(keys=["label"], dtype=torch.long),
            DeleteItemsd(
                keys=[k for k in load_keys if k != "image"]
                + [f"{k}_meta_dict" for k in load_keys]
            ),
        ]
    )
    return Compose(steps)


class MapRenameKeyd(MapTransform):
    def __init__(self, from_key: str, to_key: str):
        super().__init__(keys=[])
        self.from_key = from_key
        self.to_key = to_key

    def __call__(self, data):
        d = dict(data)
        d[self.to_key] = d.pop(self.from_key)
        return d
