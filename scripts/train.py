#!/usr/bin/env python3
"""Train 3D RetinaNet for PET+CT, PET-only, or CT-only."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from petctdetection.config import load_config, resolve_path
from petctdetection.training.trainer import train

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s][%(levelname)s] %(message)s",
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train paper-aligned 3D RetinaNet.")
    parser.add_argument("--config", required=True, type=Path, help="Modality config yaml")
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--data-root", required=True, type=Path, help="AutoPET root directory")
    parser.add_argument("--splits", default=Path("splits"), type=Path)
    args = parser.parse_args()

    cfg = load_config(args.config)
    cfg["_repo_root"] = str(ROOT)
    anchors_path = resolve_path(cfg["model"]["anchors_file"], ROOT)
    cfg["model"]["anchors_file"] = str(anchors_path)

    ckpt = train(cfg, args.manifest, args.data_root, args.splits)
    print(f"Training finished. Checkpoint: {ckpt}")


if __name__ == "__main__":
    main()
