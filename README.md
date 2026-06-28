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

Download AutoPET and set `DATA_ROOT` to the dataset root (contains `imagesTr/` and `labelsTr/`).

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
