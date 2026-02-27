"""Default configuration for the labelling pipeline.

PTv3 (Point Transformer V3) with ScanNet200 pretrained weights.
Fixed 200-class vocabulary — no open-vocabulary capability.
"""

from pathlib import Path

from app.core.scannet200_labels import CLASS_COLORS, CLASS_NAMES

# --- Paths ---
BASE_DIR = Path(__file__).resolve().parent.parent
UPLOAD_DIR = BASE_DIR / "uploads"
RESULT_DIR = BASE_DIR / "results"

UPLOAD_DIR.mkdir(exist_ok=True)
RESULT_DIR.mkdir(exist_ok=True)

# --- PTv3 model settings ---
PTV3_CHECKPOINT = "Pointcept/PointTransformerV3"
PTV3_CHECKPOINT_FILE = "scannet200-semseg-pt-v3m1-0-base/model/model_best.pth"
PTV3_GRID_SIZE = 0.02  # voxel edge length in world units
PTV3_NUM_CLASSES = 200

# --- ScanNet200 label vocabulary (200 fixed classes) ---
DEFAULT_LABELS: list[str] = list(CLASS_NAMES)
LABEL_COLORS: list[tuple[int, int, int]] = list(CLASS_COLORS)

# --- Processing ---
CONFIDENCE_THRESHOLD = 0.3
KNN_NEIGHBORS = 5
MAX_UPLOAD_SIZE_MB = 500

# --- Modal cloud GPU ---
# Set to True to dispatch processing to a Modal cloud GPU (A10G).
# Requires: pip install modal && modal token new && modal deploy app/modal_worker.py
MODAL_ENABLED = True
MODAL_GPU = "A10G"  # "T4", "A10G", "A100", "H100"
