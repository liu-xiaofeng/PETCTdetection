from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from monai.apps.detection.networks.retinanet_detector import RetinaNetDetector
from monai.apps.detection.networks.retinanet_network import RetinaNet, resnet_fpn_feature_extractor
from monai.apps.detection.utils.anchor_utils import AnchorGeneratorWithAnchorShape
from monai.losses import FocalLoss
from monai.networks.nets import resnet
from torchvision.models.detection._utils import BalancedPositiveNegativeSampler

from petctdetection.data.transforms import load_anchor_shapes


def build_retinanet_detector(cfg: dict[str, Any], device: torch.device) -> RetinaNetDetector:
    """Build 3D RetinaNet with ResNet-10 backbone and FPN levels P3-P5."""
    model_cfg = cfg["model"]
    train_cfg = cfg["training"]
    infer_cfg = cfg["inference"]

    in_channels = cfg["in_channels"]
    spatial_dims = model_cfg["spatial_dims"]
    fg_labels = model_cfg["foreground_labels"]
    returned_layers = model_cfg["returned_layers"]
    feature_map_scales = model_cfg["feature_map_scales"]
    size_divisible = model_cfg["size_divisible"]

    anchor_shapes = load_anchor_shapes(model_cfg["anchors_file"])

    anchors = AnchorGeneratorWithAnchorShape(
        feature_map_scales=feature_map_scales,
        base_anchor_shapes=anchor_shapes,
    )

    backbone = resnet.ResNet(
        block=resnet.ResNetBlock,
        layers=[1, 1, 1, 1],
        block_inplanes=resnet.get_inplanes(),
        spatial_dims=spatial_dims,
        n_input_channels=in_channels,
        conv1_t_size=3,
        conv1_t_stride=1,
    )
    fpn = resnet_fpn_feature_extractor(
        backbone=backbone,
        spatial_dims=spatial_dims,
        pretrained_backbone=False,
        returned_layers=returned_layers,
    )
    network = torch.jit.script(
        RetinaNet(
            spatial_dims=spatial_dims,
            num_classes=len(fg_labels),
            num_anchors=anchors.num_anchors_per_location()[0],
            feature_extractor=fpn,
            size_divisible=size_divisible,
        )
    )

    detector = RetinaNetDetector(network, anchors).to(device)
    detector.set_atss_matcher(
        num_candidates=train_cfg["atss_num_candidates"],
        center_in_gt=False,
    )
    detector.fg_bg_sampler = BalancedPositiveNegativeSampler(
        batch_size_per_image=train_cfg["sampler_batch_size_per_image"],
        positive_fraction=train_cfg["sampler_positive_fraction"],
    )
    detector.set_target_keys("box", "label")
    detector.set_cls_loss(FocalLoss(gamma=train_cfg["focal_gamma"]))

    sw = infer_cfg["sliding_window"]
    detector.set_sliding_window_inferer(
        roi_size=sw["roi_size"],
        sw_batch_size=sw["sw_batch_size"],
        overlap=sw["overlap"],
        mode=sw["mode"],
        device=device,
    )
    return detector


def configure_train_inference(detector: RetinaNetDetector, cfg: dict[str, Any]) -> None:
    infer_cfg = cfg["inference"]
    detector.set_box_selector_parameters(
        score_thresh=infer_cfg["train_score_thresh"],
        topk_candidates_per_level=1000,
        nms_thresh=infer_cfg["train_nms_thresh"],
        detections_per_img=100,
    )


def configure_eval_inference(detector: RetinaNetDetector, cfg: dict[str, Any], mode: str) -> None:
    if mode == "froc":
        ev = cfg["evaluation"]["froc"]
    else:
        ev = cfg["evaluation"]["ap"]
    detector.set_box_selector_parameters(
        score_thresh=ev["score_thresh"],
        topk_candidates_per_level=1000,
        nms_thresh=ev["nms_thresh"],
        detections_per_img=ev.get("max_detections_per_image", 1000),
    )


def save_checkpoint(detector: RetinaNetDetector, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.jit.save(detector.network, str(path))


def load_checkpoint(detector: RetinaNetDetector, path: str | Path, device: torch.device) -> RetinaNetDetector:
    network = torch.jit.load(str(path), map_location=device)
    detector.network = network.to(device)
    return detector
