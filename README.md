# Elder Watch — Computer Vision-Based Elder Monitoring System

A real-time, privacy-preserving fall detection system for elderly people, running on
Raspberry Pi 5 with a ceiling-mounted camera. Combines YOLOv8n person detection with
MediaPipe Pose estimation and optical flow analysis for robust, low-latency inference.

## Project Structure

```
elder_watch/
    configs/            YAML experiment and deployment configs
    data/
        loaders/        Dataset loaders for FDD, KFall, CAUCAFall
        preprocessing/  Frame extraction, augmentation, YOLO label conversion
    models/             Model wrappers, pose feature extractor, temporal classifier
    engine/             Trainer and evaluator
    tools/              Entry-point scripts: train, evaluate, export, infer
    deploy/             TFLite quantization and Raspberry Pi runtime
    alerts/             Twilio SMS notification system
    tests/              Unit tests
    assets/             Sample outputs and visualizations
```

## Setup

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Dataset preparation

#### FDD (auto-download via Kaggle API)

Set up your Kaggle credentials first:

```bash
mkdir -p ~/.kaggle
cp kaggle.json ~/.kaggle/
chmod 600 ~/.kaggle/kaggle.json
```

Then run:

```bash
python tools/download_datasets.py --dataset fdd --output data/raw
```

#### KFall

Register and download from: https://sites.google.com/view/kfalldataset
Place the extracted folder at: `data/raw/kfall/`

#### CAUCAFall

Download from the paper supplementary (Data in Brief, vol. 45, p. 108672, 2022).
Place the extracted folder at: `data/raw/caucafall/`

### 3. Preprocess datasets

```bash
python tools/preprocess.py --config configs/data.yaml
```

### 4. Train

```bash
python tools/train.py --config configs/experiment.yaml
```

### 5. Evaluate

```bash
python tools/evaluate.py --config configs/experiment.yaml --weights runs/train/weights/best.pt
```

### 6. Export and quantize for Raspberry Pi

```bash
python tools/export.py --config configs/experiment.yaml --weights runs/train/weights/best.pt
```

### 7. Run inference (desktop simulation)

```bash
python tools/infer.py --source data/raw/fdd/videos/test --weights runs/export/model_int8.tflite
```

## Configuration

All hyperparameters, paths, and deployment settings live in `configs/`.
Edit `configs/experiment.yaml` for training and `configs/deploy.yaml` for Pi deployment.
Twilio credentials go in `configs/alerts.yaml` (never commit this file).

## Citation

If you use this work, please cite the datasets:

- KFall: https://sites.google.com/view/kfalldataset
- CAUCAFall: Giraldo-Forero et al., Data in Brief, vol. 45, p. 108672, 2022
- FDD: https://falldataset.com/
