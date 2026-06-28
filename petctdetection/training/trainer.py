from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any

import torch
from monai.data import DataLoader
from monai.utils import set_determinism
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from petctdetection.data.dataset import detection_collate, make_dataset
from petctdetection.data.transforms import get_train_transforms, get_val_transforms
from petctdetection.models.retinanet import (
    build_retinanet_detector,
    configure_train_inference,
    load_checkpoint,
    save_checkpoint,
)

logger = logging.getLogger(__name__)


def _batch_has_boxes(batch) -> bool:
    return any(b.numel() > 0 for b in batch["box"])


def _to_targets(batch, device):
    return [
        {"box": b.to(device), "label": l.to(device)}
        for b, l in zip(batch["box"], batch["label"])
    ]


def _run_train_steps(model, loader, optimizer, device, max_steps: int, grad_clip: float) -> float:
    model.train()
    total_loss = 0.0
    n_steps = 0
    progress = tqdm(loader, desc="train", leave=False)
    for step, batch in enumerate(progress):
        if step >= max_steps:
            break
        if not _batch_has_boxes(batch):
            continue
        imgs = batch["image"].to(device)
        targets = _to_targets(batch, device)
        optimizer.zero_grad(set_to_none=True)
        out = model(imgs, targets)
        loss = out[model.cls_key] + out[model.box_reg_key]
        loss.backward()
        if grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.network.parameters(), grad_clip)
        optimizer.step()
        total_loss += loss.item()
        n_steps += 1
        progress.set_postfix(loss=f"{loss.item():.4f}")
    return total_loss / max(n_steps, 1)


@torch.no_grad()
def _run_val_loss(model, loader, device, max_steps: int | None = None) -> float:
    model.eval()
    total_loss = 0.0
    n_steps = 0
    for step, batch in enumerate(loader):
        if max_steps is not None and step >= max_steps:
            break
        if not _batch_has_boxes(batch):
            continue
        imgs = batch["image"].to(device)
        targets = _to_targets(batch, device)
        out = model(imgs, targets)
        loss = out[model.cls_key] + out[model.box_reg_key]
        total_loss += loss.item()
        n_steps += 1
    return total_loss / max(n_steps, 1)


def train(cfg: dict[str, Any], manifest: str | Path, data_root: str | Path, splits_dir: str | Path) -> Path:
    train_cfg = cfg["training"]
    seed = cfg.get("seed", 42)
    set_determinism(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    splits_dir = Path(splits_dir)

    train_ds = make_dataset(
        manifest,
        splits_dir / "train.txt",
        data_root,
        get_train_transforms(cfg),
        cfg,
    )
    val_ds = make_dataset(
        manifest,
        splits_dir / "val.txt",
        data_root,
        get_val_transforms(cfg),
        cfg,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=train_cfg["batch_size"],
        shuffle=True,
        num_workers=cfg["data"]["num_workers"],
        collate_fn=detection_collate,
        pin_memory=torch.cuda.is_available(),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=train_cfg["batch_size"],
        shuffle=False,
        num_workers=cfg["data"]["num_workers"],
        collate_fn=detection_collate,
        pin_memory=torch.cuda.is_available(),
    )

    model = build_retinanet_detector(cfg, device)
    configure_train_inference(model, cfg)

    ckpt_dir = Path(train_cfg["checkpoint_dir"])
    ckpt_name = train_cfg.get("checkpoint_name", "retinanet")
    ckpt_path = ckpt_dir / f"{ckpt_name}.pt"
    start_epoch = 1

    if ckpt_path.exists():
        load_checkpoint(model, ckpt_path, device)
        logger.info("Loaded checkpoint from %s", ckpt_path)

    optimizer = torch.optim.Adam(model.network.parameters(), lr=train_cfg["learning_rate"])
    scheduler_cfg = train_cfg["lr_scheduler"]
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode=scheduler_cfg.get("mode", "min"),
        factor=scheduler_cfg.get("factor", 0.1),
        patience=scheduler_cfg.get("patience", 10),
    )

    log_dir = Path(train_cfg.get("log_dir", "logs")) / ckpt_name
    writer = SummaryWriter(log_dir=str(log_dir))

    max_train_steps = train_cfg["iterations_per_epoch"]
    val_steps = min(len(val_loader), max_train_steps)

    for epoch in range(start_epoch, train_cfg["epochs"] + 1):
        t0 = time.time()
        train_loss = _run_train_steps(
            model,
            train_loader,
            optimizer,
            device,
            max_steps=max_train_steps,
            grad_clip=train_cfg.get("grad_clip_norm", 1.0),
        )
        val_loss = _run_val_loss(model, val_loader, device, max_steps=val_steps)
        scheduler.step(val_loss)

        writer.add_scalar("train/loss", train_loss, epoch)
        writer.add_scalar("val/loss", val_loss, epoch)
        writer.add_scalar("train/lr", optimizer.param_groups[0]["lr"], epoch)

        logger.info(
            "Epoch %d/%d | train_loss=%.4f | val_loss=%.4f | lr=%.2e | %.1fs",
            epoch,
            train_cfg["epochs"],
            train_loss,
            val_loss,
            optimizer.param_groups[0]["lr"],
            time.time() - t0,
        )

        if epoch == 1 or epoch % 5 == 0 or epoch == train_cfg["epochs"]:
            save_checkpoint(model, ckpt_path)
            logger.info("Saved checkpoint: %s", ckpt_path)

    writer.close()
    return ckpt_path
