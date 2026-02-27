"""FastAPI backend for the 3D point-cloud labelling pipeline.

Provides REST endpoints to upload data, run the PTv3 labelling pipeline in the
background, poll job status, and download results.  Also serves the
frontend viewer as static files.

Pipeline: Upload PLY -> PTv3 (CUDA) -> labeled point cloud
"""

from __future__ import annotations

import logging
import shutil
import tempfile
import time
import traceback
import uuid
import zipfile
from io import BytesIO
from pathlib import Path
from typing import Any

from fastapi import BackgroundTasks, FastAPI, File, HTTPException, UploadFile
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from app import config

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")

# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------

app = FastAPI(
    title="3D LiDAR Labelling Pipeline",
    description="Upload a PLY point cloud, receive a semantically labelled PLY "
    "using PTv3 (Point Transformer V3) with ScanNet200 classes.",
    version="0.2.0",
)

# ---------------------------------------------------------------------------
# In-memory job store (MVP — no database)
# ---------------------------------------------------------------------------

# job_id -> job info dict
_jobs: dict[str, dict[str, Any]] = {}


def _new_job() -> str:
    """Create a new job entry and return its id."""
    job_id = uuid.uuid4().hex[:12]
    _jobs[job_id] = {
        "status": "pending",
        "progress": "Queued",
        "created_at": time.time(),
        "result": None,
        "error": None,
        # Detailed progress fields
        "stage": "queued",
        "percent": 0,
    }
    return job_id


# ---------------------------------------------------------------------------
# Modal cloud GPU support
# ---------------------------------------------------------------------------

def _is_modal_enabled() -> bool:
    """Check whether Modal cloud dispatch is configured and available."""
    if not getattr(config, "MODAL_ENABLED", False):
        return False
    try:
        import modal  # noqa: F401
        return True
    except ImportError:
        logger.warning(
            "MODAL_ENABLED is True but the 'modal' package is not installed. "
            "Falling back to local processing.  pip install modal"
        )
        return False


# ---------------------------------------------------------------------------
# Background worker — Modal (cloud GPU)
# ---------------------------------------------------------------------------

def _run_pipeline_modal(
    job_id: str,
    ply_bytes: bytes,
    output_dir: Path,
) -> None:
    """Dispatch PTv3 inference to a Modal cloud GPU and write results locally.

    Sends the raw PLY bytes to the deployed Modal function, receives
    a result ZIP, and extracts it to *output_dir*.
    """
    import modal

    try:
        _jobs[job_id]["status"] = "processing"
        _jobs[job_id]["progress"] = "Sending data to cloud GPU..."
        _jobs[job_id]["stage"] = "uploading"
        _jobs[job_id]["percent"] = 5

        # Look up the deployed function by name.
        run_remote = modal.Function.from_name(
            "lidar-labeller", "run_ptv3_remote"
        )

        _jobs[job_id]["progress"] = "Running PTv3 on cloud GPU (CUDA)..."
        _jobs[job_id]["stage"] = "processing_remote"
        _jobs[job_id]["percent"] = 15

        result = run_remote.remote(ply_bytes=ply_bytes)

        # Extract result ZIP into output_dir.
        result_zip_bytes: bytes = result["result_zip"]
        summary: dict = result["summary"]

        import zipfile as zf_mod
        from io import BytesIO as BIO

        with zf_mod.ZipFile(BIO(result_zip_bytes)) as rz:
            rz.extractall(output_dir)

        # Build a result dict matching local pipeline output format.
        full_result = {
            "labeled_ply": str(output_dir / "labeled.ply"),
            "colored_ply": str(output_dir / "colored.ply"),
            "labels_json": str(output_dir / "labels.json"),
            **summary,
        }

        _jobs[job_id]["status"] = "completed"
        _jobs[job_id]["progress"] = "Done"
        _jobs[job_id]["percent"] = 100
        _jobs[job_id]["stage"] = "done"
        _jobs[job_id]["result"] = full_result

        logger.info("Job %s completed via Modal cloud GPU.", job_id)

    except Exception as exc:
        _jobs[job_id]["status"] = "failed"
        _jobs[job_id]["progress"] = "Failed"
        _jobs[job_id]["error"] = f"{type(exc).__name__}: {exc}"
        logger.error("Job %s (Modal) failed:\n%s", job_id, traceback.format_exc())


# ---------------------------------------------------------------------------
# Background worker — local (CUDA only — PTv3 requires GPU)
# ---------------------------------------------------------------------------

def _run_pipeline_local(
    job_id: str,
    ply_path: Path,
    output_dir: Path,
    tmp_dir: str,
) -> None:
    """Execute the PTv3 pipeline locally.

    PTv3 requires CUDA — will fail with a clear error on MPS/CPU.
    Updates the in-memory job store with progress, result, or error info.
    Cleans up the temporary directory when finished.
    """
    from app.core.ptv3_pipeline import run_ptv3_pipeline

    def _on_progress(update: dict) -> None:
        """Write pipeline progress into the in-memory job store."""
        job = _jobs[job_id]
        job["progress"] = update.get("message", job["progress"])
        job["stage"] = update.get("stage", job["stage"])
        job["percent"] = update.get("percent", job["percent"])

    try:
        _jobs[job_id]["status"] = "processing"
        _jobs[job_id]["progress"] = "Running PTv3 pipeline ..."

        result = run_ptv3_pipeline(
            ply_path=ply_path,
            output_dir=output_dir,
            progress_callback=_on_progress,
        )

        _jobs[job_id]["status"] = "completed"
        _jobs[job_id]["progress"] = "Done"
        _jobs[job_id]["result"] = result

        logger.info("Job %s completed successfully (local).", job_id)

    except Exception as exc:
        _jobs[job_id]["status"] = "failed"
        _jobs[job_id]["progress"] = "Failed"
        _jobs[job_id]["error"] = f"{type(exc).__name__}: {exc}"
        logger.error(
            "Job %s failed:\n%s", job_id, traceback.format_exc()
        )

    finally:
        # Clean up the temporary directory.
        shutil.rmtree(tmp_dir, ignore_errors=True)


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.post("/api/label")
async def label_upload(
    background_tasks: BackgroundTasks,
    ply_file: UploadFile = File(..., description="PLY point cloud file"),
) -> JSONResponse:
    """Accept a single PLY file for PTv3 semantic segmentation.

    No images or camera poses required — PTv3 operates directly on 3D points.
    Returns a ``job_id`` immediately. Use ``/api/status/{job_id}`` to poll.
    """
    ply_bytes = await ply_file.read()
    ply_mb = len(ply_bytes) / (1024 * 1024)

    if ply_mb > config.MAX_UPLOAD_SIZE_MB:
        raise HTTPException(
            status_code=413,
            detail=f"Upload size ({ply_mb:.1f} MB) exceeds the "
            f"{config.MAX_UPLOAD_SIZE_MB} MB limit.",
        )

    # Write PLY to temp location
    tmp_dir = tempfile.mkdtemp(prefix="lidar_", dir=str(config.UPLOAD_DIR))
    tmp_path = Path(tmp_dir)
    ply_path = tmp_path / "pointcloud.ply"
    ply_path.write_bytes(ply_bytes)

    # Create job and schedule processing
    job_id = _new_job()
    output_dir = config.RESULT_DIR / job_id
    output_dir.mkdir(parents=True, exist_ok=True)

    if _is_modal_enabled():
        background_tasks.add_task(
            _run_pipeline_modal,
            job_id=job_id,
            ply_bytes=ply_bytes,
            output_dir=output_dir,
        )
        shutil.rmtree(tmp_dir, ignore_errors=True)
        logger.info(
            "Job %s created -> Modal cloud GPU (PLY %.1f MB).",
            job_id, ply_mb,
        )
    else:
        background_tasks.add_task(
            _run_pipeline_local,
            job_id=job_id,
            ply_path=ply_path,
            output_dir=output_dir,
            tmp_dir=tmp_dir,
        )
        logger.info(
            "Job %s created -> local processing (PLY %.1f MB). "
            "Note: PTv3 requires CUDA GPU.",
            job_id, ply_mb,
        )

    return JSONResponse(
        status_code=202,
        content={"job_id": job_id, "status": "pending"},
    )


@app.get("/api/status/{job_id}")
async def job_status(job_id: str) -> JSONResponse:
    """Return the current status and progress of a labelling job."""
    job = _jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found.")

    payload: dict[str, Any] = {
        "job_id": job_id,
        "status": job["status"],
        "progress": job["progress"],
        "stage": job.get("stage", "queued"),
        "percent": job.get("percent", 0),
    }

    if job["status"] == "completed" and job["result"]:
        payload["result"] = {
            "n_points": job["result"]["n_points"],
            "n_labelled": job["result"]["n_labelled"],
            "label_distribution": job["result"]["label_distribution"],
        }

    if job["status"] == "failed":
        payload["error"] = job["error"]

    return JSONResponse(content=payload)


@app.get("/api/result/{job_id}")
async def job_result(job_id: str) -> StreamingResponse:
    """Download the labelling results as a ZIP.

    The returned ZIP contains ``labeled.ply``, ``colored.ply``, and
    ``labels.json``.

    Returns 404 if the job does not exist or is not yet completed.
    """
    job = _jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found.")

    if job["status"] != "completed":
        raise HTTPException(
            status_code=404,
            detail=f"Job is not ready (current status: {job['status']}).",
        )

    result = job["result"]
    labeled_ply = Path(result["labeled_ply"])
    colored_ply = Path(result["colored_ply"])
    labels_json = Path(result["labels_json"])

    # Verify result files still exist.
    for p in (labeled_ply, colored_ply, labels_json):
        if not p.exists():
            raise HTTPException(
                status_code=500,
                detail=f"Result file missing on server: {p.name}",
            )

    # Build an in-memory ZIP of the result files.
    buf = BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(labeled_ply, arcname="labeled.ply")
        zf.write(colored_ply, arcname="colored.ply")
        zf.write(labels_json, arcname="labels.json")
    buf.seek(0)

    return StreamingResponse(
        buf,
        media_type="application/zip",
        headers={
            "Content-Disposition": f'attachment; filename="result_{job_id}.zip"'
        },
    )


@app.get("/api/result/{job_id}/colored.ply")
async def job_colored_ply(job_id: str) -> StreamingResponse:
    """Download just the label-coloured PLY file (for the viewer)."""
    job = _jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found.")
    if job["status"] != "completed":
        raise HTTPException(status_code=404, detail="Job is not ready.")

    colored_ply = Path(job["result"]["colored_ply"])
    if not colored_ply.exists():
        raise HTTPException(status_code=500, detail="Result file missing.")

    buf = BytesIO(colored_ply.read_bytes())
    return StreamingResponse(
        buf,
        media_type="application/octet-stream",
        headers={"Content-Disposition": 'attachment; filename="colored.ply"'},
    )


@app.get("/api/result/{job_id}/labeled.ply")
async def job_labeled_ply(job_id: str) -> StreamingResponse:
    """Download the labeled PLY file (with label + confidence properties)."""
    job = _jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found.")
    if job["status"] != "completed":
        raise HTTPException(status_code=404, detail="Job is not ready.")

    labeled_ply = Path(job["result"]["labeled_ply"])
    if not labeled_ply.exists():
        raise HTTPException(status_code=500, detail="Result file missing.")

    buf = BytesIO(labeled_ply.read_bytes())
    return StreamingResponse(
        buf,
        media_type="application/octet-stream",
        headers={"Content-Disposition": 'attachment; filename="labeled.ply"'},
    )


@app.get("/api/labels")
async def default_labels() -> JSONResponse:
    """Return the ScanNet200 label vocabulary (200 fixed classes)."""
    return JSONResponse(content={"labels": config.DEFAULT_LABELS})


# ---------------------------------------------------------------------------
# Static frontend files
# ---------------------------------------------------------------------------

_FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"

if _FRONTEND_DIR.is_dir():
    # Mount AFTER API routes so /api/* is matched first.
    app.mount("/", StaticFiles(directory=str(_FRONTEND_DIR), html=True), name="frontend")
else:
    logger.warning(
        "Frontend directory not found at %s — static file serving disabled.",
        _FRONTEND_DIR,
    )
