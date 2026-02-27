# 3D LiDAR Point Cloud Labeller

Auto-label 3D point clouds from iPhone LiDAR scans using **Point Transformer V3 (PTv3)** with the **ScanNet200** pretrained checkpoint. Upload a single PLY file exported from Polycam, KIRI Engine, or any 3D scanning app, and get back a semantically segmented point cloud with 200 indoor object classes.

![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115%2B-009688)
![PyTorch](https://img.shields.io/badge/PyTorch-2.5%2B-EE4C2C)
![License](https://img.shields.io/badge/license-MIT-green)

---

## Features

- **Direct 3D inference** — no camera calibration, no image projection, no multi-view fusion. PTv3 operates directly on the point cloud geometry and color.
- **200 ScanNet200 classes** — walls, chairs, tables, doors, appliances, furniture, fixtures, and more. Full indoor semantic vocabulary.
- **Cloud GPU inference via Modal** — CUDA-dependent operations run on an A10G GPU through [Modal](https://modal.com), so no local GPU is required.
- **Interactive 3D viewer** — built-in Three.js viewer with original/label color toggle, adjustable point size, label legend, and PLY download.
- **Simple upload** — single PLY file in, labeled PLY + color-coded PLY + JSON label map out.

---

## How It Works

```
PLY Point Cloud (x, y, z, r, g, b)
         │
         ▼
┌─────────────────────────────────┐
│  1. Preprocessing               │
│     Normalize colors (0-1)      │
│     Center-shift coordinates    │
│     Voxel grid sampling (0.02m) │  ← FNV hash deduplication
└─────────────────────────────────┘
         │
         ▼
┌─────────────────────────────────┐
│  2. PTv3 Inference              │
│     Point Transformer V3        │  ← CUDA, A10G GPU via Modal
│     ScanNet200 pretrained       │  ← 555MB checkpoint
│     200-class segmentation      │
└─────────────────────────────────┘
         │
         ▼
┌─────────────────────────────────┐
│  3. Postprocessing              │
│     Upsample to original res    │  ← inverse voxel indices
│     KNN label propagation       │  ← k=5, confidence > 0.3
└─────────────────────────────────┘
         │
         ▼
   labeled.ply + colored.ply + labels.json
```

**Voxelization** reduces the point cloud to a regular grid (0.02m spacing) for efficient inference. Predictions are upsampled back to full resolution using inverse voxel indices. Low-confidence points (softmax < 0.3) inherit labels from their 5 nearest confident neighbors with a minimum agreement of 3/5.

---

## Quick Start

### Prerequisites

- Python 3.10+
- A [Modal](https://modal.com) account (free tier works)

### Installation

```bash
# Clone the repo
git clone https://github.com/timscheuerai/3D-Lidar-Classifier.git
cd 3D-Lidar-Classifier

# Create a virtual environment (recommended)
python -m venv .venv
source .venv/bin/activate

# Install dependencies
pip install -e .
```

### Deploy the Modal GPU Worker

The PTv3 model requires CUDA and runs on Modal's cloud GPUs. Deploy the worker function:

```bash
pip install modal
modal token new          # authenticate with Modal
modal deploy app/modal_worker.py
```

This builds a container image with PyTorch + CUDA 12.4, spconv, Pointcept, and the PTv3 checkpoint (~555MB, downloaded from HuggingFace at build time).

### Start the Server

```bash
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

Open [http://localhost:8000](http://localhost:8000) in your browser.

### Usage

1. Export a PLY point cloud from **Polycam**, **KIRI Engine**, or any 3D scanner
2. Drag and drop the `.ply` file onto the upload zone
3. Wait for processing (typically 30-90 seconds depending on point count)
4. Explore the labeled result in the interactive 3D viewer
5. Toggle between original colors and label colors
6. Download the labeled PLY file

---

## Project Structure

```
app/
├── main.py                     # FastAPI endpoints + job management
├── config.py                   # PTv3 settings, ScanNet200 labels, paths
├── modal_worker.py             # Modal cloud GPU worker (PTv3 inference)
└── core/
    ├── ply_io.py               # Read/write PLY files (plyfile)
    ├── scannet200_labels.py    # 200 class names, IDs, RGB color palette
    ├── ptv3_preprocessor.py    # Voxelization + normalization (Pointcept-compatible)
    ├── ptv3_model.py           # PTv3 model wrapper + HuggingFace checkpoint
    ├── ptv3_postprocess.py     # Upsample + KNN smoothing
    ├── ptv3_pipeline.py        # End-to-end orchestrator
    ├── fusion.py               # KNN label propagation
    └── camera.py               # Polycam camera parser (unused by PTv3)

frontend/
├── index.html                  # Upload UI + Three.js viewer
├── viewer.js                   # PLY parser + point cloud rendering
└── style.css                   # Dark theme

tests/
├── test_ptv3_preprocessing.py  # Preprocessing unit tests (no CUDA needed)
├── test_ptv3_pipeline.py       # Integration tests (CUDA-gated)
└── test_optimizations.py       # KNN propagation tests
```

---

## API Reference

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/api/label` | Upload a PLY file and start a labelling job |
| `GET` | `/api/status/{job_id}` | Poll job status and progress |
| `GET` | `/api/result/{job_id}` | Download result as ZIP (labeled.ply + colored.ply + labels.json) |
| `GET` | `/api/result/{job_id}/labeled.ply` | Download labeled PLY only |
| `GET` | `/api/result/{job_id}/colored.ply` | Download color-coded PLY only |
| `GET` | `/api/labels` | List the ScanNet200 label vocabulary (200 classes) |

### Example: Upload via cURL

```bash
# Upload a PLY file
curl -X POST http://localhost:8000/api/label \
  -F "ply_file=@my_scan.ply"
# Returns: {"job_id": "abc123", "status": "pending"}

# Poll status
curl http://localhost:8000/api/status/abc123

# Download results
curl -O http://localhost:8000/api/result/abc123
```

---

## Input Format

A single **PLY file** with at minimum these vertex properties:

| Property | Type | Description |
|----------|------|-------------|
| `x`, `y`, `z` | float | 3D coordinates |
| `red`, `green`, `blue` | uint8 | Per-point RGB color |

No images, camera poses, or metadata needed. Direct PLY exports from Polycam, KIRI Engine, 3D Scanner App, and similar tools work out of the box.

---

## Output Files

| File | Description |
|------|-------------|
| `labeled.ply` | Original PLY with added `label` (int) and `confidence` (float) properties per vertex |
| `colored.ply` | PLY with vertex colors replaced by the ScanNet200 label color palette |
| `labels.json` | Mapping of label ID to class name (200 entries) |

---

## ScanNet200 Classes

The model predicts from a fixed vocabulary of 200 indoor semantic classes including:

> wall, chair, floor, table, door, couch, cabinet, shelf, desk, bed, pillow, sink, window, toilet, bookshelf, monitor, curtain, refrigerator, lamp, towel, clothes, tv, counter, dresser, plant, ceiling, bathtub, dining table, keyboard, bag, trash can, microwave, stove, washing machine, mirror, laptop, oven, plate, piano, fireplace, ...

See [`app/core/scannet200_labels.py`](app/core/scannet200_labels.py) for the full list.

---

## Configuration

All tunables are in [`app/config.py`](app/config.py):

| Parameter | Default | Description |
|-----------|---------|-------------|
| `PTV3_GRID_SIZE` | `0.02` | Voxel edge length (meters) |
| `PTV3_NUM_CLASSES` | `200` | Number of semantic classes |
| `CONFIDENCE_THRESHOLD` | `0.3` | Minimum softmax confidence for a prediction |
| `KNN_NEIGHBORS` | `5` | Number of neighbors for KNN label propagation |
| `MAX_UPLOAD_SIZE_MB` | `500` | Maximum upload file size |
| `MODAL_GPU` | `A10G` | Modal GPU type (T4, A10G, A100, H100) |

---

## Testing

```bash
# Install dev dependencies
pip install -e ".[dev]"

# Run preprocessing tests (no CUDA needed)
pytest tests/test_ptv3_preprocessing.py -v

# Run KNN propagation tests
pytest tests/test_optimizations.py -v

# Full test suite (CUDA tests auto-skipped without GPU)
pytest tests/ -v
```

---

## Tech Stack

- **[Point Transformer V3](https://github.com/Pointcept/Pointcept)** — state-of-the-art 3D point cloud transformer
- **[Pointcept](https://github.com/Pointcept/Pointcept)** — training framework and pretrained checkpoints
- **[Modal](https://modal.com)** — serverless cloud GPU infrastructure
- **[FastAPI](https://fastapi.tiangolo.com)** — async Python web framework
- **[Three.js](https://threejs.org)** — WebGL 3D viewer
- **[PyTorch](https://pytorch.org)** — deep learning framework
- **[Open3D](http://www.open3d.org)** — 3D data processing
- **[spconv](https://github.com/traveller59/spconv)** — sparse convolution for 3D data

---

## Design Decisions

| Decision | Rationale |
|----------|-----------|
| **PTv3 over SAM2+CLIP** | Direct 3D inference eliminates camera calibration errors, projection artifacts, and multi-view fusion complexity. Trade-off: fixed 200-class vocabulary instead of open-vocabulary. |
| **CUDA via Modal** | PTv3 depends on custom CUDA kernels (pointops, spconv) with no MPS/CPU fallback. Modal provides on-demand A10G GPUs without managing infrastructure. |
| **Pointcept-exact preprocessing** | Voxel grid sampling, color normalization, and coordinate centering must exactly replicate Pointcept's test-time transforms or predictions will be wrong. |
| **KNN label propagation** | Low-confidence voxels get filled by majority vote from 5 nearest confident neighbors, reducing noise at object boundaries. |
| **In-memory job store** | MVP simplicity — no database dependency. Jobs are tracked in a Python dict. Suitable for single-server, single-user deployments. |

---

## Acknowledgments

- [Pointcept](https://github.com/Pointcept/Pointcept) for PTv3 model architecture and pretrained ScanNet200 weights
- [ScanNet200](https://kaldir.vc.in.tum.de/scannet_benchmark/) benchmark for the 200-class indoor semantic label vocabulary
