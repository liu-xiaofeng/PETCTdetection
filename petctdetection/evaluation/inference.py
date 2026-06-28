from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
from monai.data import DataLoader, Dataset
from monai.utils import set_determinism
from tqdm import tqdm

from petctdetection.data.dataset import detection_collate, make_dataset
from petctdetection.data.transforms import get_eval_transforms
from petctdetection.models.retinanet import (
    build_retinanet_detector,
    configure_eval_inference,
    load_checkpoint,
)


@torch.no_grad()
def run_detector_on_dataset(
    cfg: dict[str, Any],
    manifest: str | Path,
    data_root: str | Path,
    split_file: str | Path,
    checkpoint: str | Path,
    mode: str = "froc",
) -> tuple[list[tuple[np.ndarray, np.ndarray]], list[np.ndarray], list[str]]:
    """
    Run sliding-window inference on full (axially cropped) volumes.
    Returns per-scan (pred_boxes, pred_scores), gt_boxes list, and case_ids.
    """
    set_determinism(cfg.get("seed", 42))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    eval_ds = make_dataset(
        manifest,
        split_file,
        data_root,
        get_eval_transforms(cfg, filter_min_vol=True),
        cfg,
    )
    loader = DataLoader(
        eval_ds,
        batch_size=1,
        shuffle=False,
        num_workers=cfg["data"]["num_workers"],
        collate_fn=detection_collate,
    )

    model = build_retinanet_detector(cfg, device)
    configure_eval_inference(model, cfg, mode=mode)
    load_checkpoint(model, checkpoint, device)
    model.eval()

    scan_preds: list[tuple[np.ndarray, np.ndarray]] = []
    scan_gts: list[np.ndarray] = []
    case_ids: list[str] = []

    for batch in tqdm(loader, desc="inference"):
        imgs = batch["image"].to(device)
        outputs = model(imgs)
        pred = outputs[0]
        pred_boxes = pred.get("box", torch.empty(0, 6)).detach().cpu().numpy()
        pred_scores = pred.get("label_scores", torch.empty(0)).detach().cpu().numpy()

        gt_boxes = batch["box"][0].detach().cpu().numpy()
        case_id = batch.get("case_id", [""])[0] if "case_id" in batch else ""

        scan_preds.append((pred_boxes, pred_scores))
        scan_gts.append(gt_boxes)
        case_ids.append(str(case_id))

    return scan_preds, scan_gts, case_ids
