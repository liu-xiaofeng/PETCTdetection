# PET/CT 3D Lesion Detection (M3DRetinaNet)

Paper-aligned implementation for whole-body FDG PET/CT lesion detection and localization using a multimodal 3D RetinaNet, as described in:

> *Quantifying Detectability and Localization of Multiple Lesions in Whole-Body FDG PET/CT with Multimodal 3D Deep Learning* (JMI submission / SPIE Medical Imaging 2026 (Oral presentation) extension).

This repository provides training and evaluation code for three input configurations:

- **PET+CT** (2-channel concatenation)
- **PET-only**
- **CT-only**

**No patient data, checkpoints, or result files are included.** You must download the [AutoPET dataset](https://autopet.grand-challenge.org/) locally.

## Requirements

- Python 3.10+
- CUDA-capable GPU (paper: NVIDIA A100)
- See [`requirements.txt`](requirements.txt)

```bash
cd PETCTdetection
pip install -r requirements.txt
```

## Quick start

### 1. Prepare data

Download AutoPET v1.1 and set `DATA_ROOT` to the dataset root (contains `imagesTr/` and `labelsTr/`).

Build an anonymized manifest (paths use `case_XXXX` only; no Study UIDs in the public manifest):

```bash
export DATA_ROOT=/path/to/autopet
python scripts/build_manifest.py --data-root "$DATA_ROOT" --out data/manifest.csv --scan-lesions
python scripts/materialize_anonymized_paths.py \
  --data-root "$DATA_ROOT" --mapping data/filename_map.csv --out-root /path/to/autopet_anon
export DATA_ROOT=/path/to/autopet_anon
```

`data/manifest.csv` and `data/filename_map.csv` are gitignored. **Do not commit** `filename_map.csv` — it links anonymized IDs to original AutoPET filenames.

### 2. Create splits (700 / 114 / 200)

Subject-independent, stratified by `has_lesion` (seed=42), matching the paper:

```bash
python scripts/create_splits.py --manifest data/manifest.csv --out splits/
```

### 3. Compute k-means anchor shapes (3 clusters)

Run on the **training** split before training:

```bash
python scripts/compute_anchors.py \
  --manifest data/manifest.csv \
  --data-root "$DATA_ROOT" \
  --split splits/train.txt \
  --out configs/anchors.json
```

### 4. Train

```bash
# PET+CT
python scripts/train.py --config configs/pet_ct.yaml \
  --manifest data/manifest.csv --data-root "$DATA_ROOT" --splits splits/

# PET-only
python scripts/train.py --config configs/pet_only.yaml \
  --manifest data/manifest.csv --data-root "$DATA_ROOT" --splits splits/

# CT-only
python scripts/train.py --config configs/ct_only.yaml \
  --manifest data/manifest.csv --data-root "$DATA_ROOT" --splits splits/
```

Checkpoints are saved under `checkpoints/` (e.g. `checkpoints/retinanet_petct.pt`).

### 5. Evaluate

**FROC** (test set, IoU≥0.25, no score threshold, full-volume sliding-window inference):

```bash
python scripts/evaluate_froc.py --config configs/pet_ct.yaml \
  --manifest data/manifest.csv --data-root "$DATA_ROOT" --splits splits/ \
  --checkpoint checkpoints/retinanet_petct.pt --out-dir outputs/froc_petct
```

**AP** (IoU 0.1 / 0.25 / 0.5; score≥0.5, NMS 0.1, top-10 per scan):

```bash
python scripts/evaluate_ap.py --config configs/pet_ct.yaml \
  --manifest data/manifest.csv --data-root "$DATA_ROOT" --splits splits/ \
  --checkpoint checkpoints/retinanet_petct.pt --out outputs/ap_petct.json
```

**Size-stratified FROC** (KMeans on GT bbox size, 3 clusters):

```bash
python scripts/evaluate_froc_by_size.py --config configs/pet_ct.yaml \
  --manifest data/manifest.csv --data-root "$DATA_ROOT" --splits splits/ \
  --checkpoint checkpoints/retinanet_petct.pt --out-dir outputs/froc_by_size_petct
```

## Paper ↔ code mapping

| Paper (Methods) | This repo |
|-----------------|-----------|
| 1014 studies; 700/114/200 split | `scripts/create_splits.py` + `configs/default.yaml` |
| Axial crop 400×400×200, no resize | `AxialCropPadD` in `petctdetection/data/transforms.py` |
| Exclude lesions &lt;3 voxels (evaluation only) | `FilterSegObjectsByVolumeD(min_vol=3)` in eval transforms |
| ResNet-10 + FPN P3–P5 | `returned_layers: [2,3,4]`, `feature_map_scales: [8,16,32]` |
| 3 k-means anchor sizes | `scripts/compute_anchors.py` → `configs/anchors.json` |
| 500 epochs, 175 iter/epoch, batch 2, Adam 1e-4 | `petctdetection/training/trainer.py` |
| Val loss plateau 10 epochs → lr×0.1 | `ReduceLROnPlateau` in trainer |
| Val loss | Center crop (deterministic), not random patch |
| FROC: IoU≥0.25, no score cut | `evaluation.froc.iou_threshold: 0.25`, `score_thresh: 0.0` |
| AP: score≥0.5, NMS 0.1, top 10 | `evaluation.ap` in `configs/default.yaml` |
| PET+CT / PET / CT inputs | `configs/pet_ct.yaml`, `pet_only.yaml`, `ct_only.yaml` |

### Documented implementation choices (paper text incomplete)

These are explicit, reproducible choices where the manuscript does not specify every detail:

| Topic | Paper | This repository |
|-------|-------|-----------------|
| Training patches | Axial standardization to 400×400×200 | Plus random **96³** crops (MONAI RetinaNet / sliding-window compatible) |
| `<3` voxel lesions | Excluded from **analysis** | Filtered in **eval** transforms only; kept for training labels |
| FROC NMS | No score threshold stated | `score_thresh=0`, `nms_thresh=0` to retain full score range |
| Anchor numeric values | Figure 2 (k-means) | Must run `compute_anchors.py`; shipped `anchors.json` is a placeholder |
| Split reproduction | 700/114/200, stratified | Requires `build_manifest.py` case ordering (sorted PET filenames) + seed 42 |

### Deviations removed from local prototyping code

Earlier exploratory notebooks are **not** included. Corrections vs. those drafts:

- No subsampling to ~502 cases
- No 1000-epoch continuation training
- No `IOU_THRESHOLD=0.01` or one-patch-per-scan evaluation
- No manual FROC curve adjustment (`smooth_transition` / `SHIFT_CONFIG`)

## Project layout

```
configs/          # Hyperparameters (paper defaults)
scripts/          # CLI entry points
petctdetection/   # Library: data, models, training, evaluation
notebooks/        # Thin wrappers (optional)
data/             # manifest.example.csv only (no real data)
splits/           # Generated train/val/test case_id lists
```

## Citation

If you use this code, please cite the paper 

Liu, X., Xia, M., Chemli, Y., El Fakhri, G., Liu, C. and Ouyang, J., 2026. AI-driven multi-lesion detection in whole-body FDG PET/CT. SPIE Medical Imaging 2026: Image Perception, Observer Performance, and Technology Assessment, 13928, p.1392808. (Oral presentation)

https://www.spiedigitallibrary.org/conference-proceedings-of-spie/13928/3087729/AIdriven-multilesion-detection-in-wholebody-FDG-PETCT/10.1117/12.3087729.full


## License

MIT — see [LICENSE](LICENSE).
