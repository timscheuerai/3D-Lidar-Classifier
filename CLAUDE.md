# 3D LiDAR Labeller

## What This Is

Auto-label 3D point clouds from iPhone LiDAR scans (Polycam/KIRI Engine exports). Upload a single PLY point cloud, get back a semantically labelled point cloud with 200 ScanNet200 classes.

**Fixed vocabulary**: 200 ScanNet200 indoor semantic classes. No open-vocabulary capability.

**CUDA required**: PTv3 uses custom CUDA kernels (pointops, spconv). No MPS/CPU fallback. All inference runs via Modal A10G cloud GPU.

## Architecture: Direct 3D Inference (PTv3)

```
Upload PLY point cloud
       │
       ▼
┌──────────────────────────────┐
│  Preprocessing:              │
│    Normalize colors (0-1)    │
│    Center-shift coordinates  │
│    Voxel grid sampling       │   (FNV hash, grid_size=0.02)
└──────────────────────────────┘
       │
       ▼
┌──────────────────────────────┐
│  PTv3 Forward Pass:          │
│    Point Transformer V3      │   (CUDA, A10G GPU)
│    ScanNet200 pretrained     │   (200 classes, 555MB checkpoint)
│    Semantic segmentation     │
└──────────────────────────────┘
       │
       ▼
┌──────────────────────────────┐
│  Postprocessing:             │
│    Upsample to original res  │   (inverse voxel indices)
│    KNN label propagation     │   (low-confidence fill)
└──────────────────────────────┘
       │
       ▼
  Labeled PLY + colored PLY + labels.json
```

## Project Structure

```
app/
  main.py                    # FastAPI endpoints + job management
  config.py                  # PTv3 settings, ScanNet200 labels, paths
  modal_worker.py            # Modal cloud GPU worker (PTv3 inference)
  core/
    ply_io.py                # Read/write PLY files (plyfile)
    camera.py                # Parse Polycam camera JSONs (kept, unused by PTv3)
    scannet200_labels.py     # 200 class names, IDs, RGB color palette
    ptv3_preprocessor.py     # Voxelization + normalization (matches Pointcept)
    ptv3_model.py            # PTv3 model wrapper + HuggingFace checkpoint
    ptv3_postprocess.py      # Upsample + KNN smoothing
    ptv3_pipeline.py         # End-to-end orchestrator
    fusion.py                # KNN label propagation (used by postprocessor)
frontend/
  index.html                 # Upload UI (PLY only) + Three.js viewer
  viewer.js                  # PLY parser + point cloud rendering (200 colors)
  style.css                  # Dark theme
tests/
  test_ptv3_preprocessing.py # Preprocessing unit tests (no CUDA needed)
  test_ptv3_pipeline.py      # Integration tests (CUDA-gated)
  test_optimizations.py      # KNN propagation tests
```

## Running

```bash
# Install dependencies
pip install -e .

# Start the server (frontend + API)
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000

# Deploy Modal worker (required for inference)
pip install modal
modal token new
modal deploy app/modal_worker.py
```

Then open http://localhost:8000 in your browser.

## Upload Format

Single PLY file — no images or camera poses needed.

The PLY should contain at minimum `x, y, z, red, green, blue` vertex properties. Exported directly from Polycam, KIRI Engine, or any 3D scanning app.

## API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| POST | `/api/label` | Upload PLY file, start labelling job |
| GET | `/api/status/{job_id}` | Poll job status |
| GET | `/api/result/{job_id}` | Download result ZIP |
| GET | `/api/result/{job_id}/labeled.ply` | Download labeled PLY only |
| GET | `/api/result/{job_id}/colored.ply` | Download color-coded PLY only |
| GET | `/api/labels` | List ScanNet200 label vocabulary (200 classes) |

## Key Design Decisions

- **PTv3 over SAM2+CLIP**: Direct 3D inference eliminates camera calibration errors, projection issues, and multi-view fusion complexity. Trade-off: fixed 200-class vocabulary instead of open-vocabulary.
- **CUDA required**: PTv3 custom CUDA kernels (pointops, spconv) cannot run on MPS or CPU. All inference dispatched to Modal A10G GPU.
- **Preprocessing must match Pointcept exactly**: Voxel grid sampling (FNV hash), color normalization (uint8->float [0,1]), and coordinate centering must replicate Pointcept's test-time transforms or predictions will be wrong.
- **ScanNet200 checkpoint**: HuggingFace `Pointcept/PointTransformerV3/scannet200-semseg-pt-v3m1-0-base/model_best.pth` (~555MB).
- **KNN propagation**: Low-confidence points (below 0.3 softmax) inherit labels from k=5 nearest confident neighbours, with minimum agreement of 3/5.
- **Voxelization**: Grid size 0.02m. Points within the same voxel share a single prediction. Upsampled back to original resolution via inverse indices.

## Configuration

All tunables are in `app/config.py`:
- `PTV3_CHECKPOINT` — HuggingFace repo ID
- `PTV3_CHECKPOINT_FILE` — checkpoint path within repo
- `PTV3_GRID_SIZE` — 0.02 voxel edge length
- `PTV3_NUM_CLASSES` — 200 (ScanNet200)
- `DEFAULT_LABELS` — 200 ScanNet200 class names (from scannet200_labels.py)
- `LABEL_COLORS` — 200 distinct RGB colors (from scannet200_labels.py)
- `CONFIDENCE_THRESHOLD` — 0.3 minimum softmax confidence
- `KNN_NEIGHBORS` — 5 neighbours for propagation

## Testing

```bash
pip install -e ".[dev]"

# Preprocessing tests (no CUDA needed)
pytest tests/test_ptv3_preprocessing.py

# KNN propagation tests
pytest tests/test_optimizations.py

# Full test suite (CUDA tests auto-skipped without GPU)
pytest tests/
```

## Verification

1. Deploy Modal worker: `modal deploy app/modal_worker.py`
2. Start server: `uvicorn app.main:app --reload --host 0.0.0.0 --port 8000`
3. Upload a Polycam PLY via the web UI
4. Download `colored.ply` and open in MeshLab/CloudCompare to visually confirm labels
