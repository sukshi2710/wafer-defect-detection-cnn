"""
FastAPI Web Application Backend: Semiconductor Wafer Defect Detection & Grad-CAM Studio.

Serves:
- Interactive HTML5/CSS3/JS single-page web app at `/`
- Real-time TensorFlow/Keras CNN inference & Grad-CAM explainability API at `/api/*`
- Evaluation artifacts at `/outputs/*`

Run:
    python server.py
"""

import base64
import io
import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np
import tensorflow as tf
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent
SRC_DIR = BASE_DIR / "src"
STATIC_DIR = BASE_DIR / "static"
OUTPUTS_DIR = BASE_DIR / "outputs"
MODEL_PATH = BASE_DIR / "models" / "wafer_cnn_best.keras"
REPORT_PATH = OUTPUTS_DIR / "classification_report.txt"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from dataset import (
    DEFECT_CLASSES,
    generate_single_synthetic_wafer,
    one_hot_encode_wafers,
)
from gradcam import make_gradcam_heatmap, overlay_gradcam, wafer_to_rgb

# ---------------------------------------------------------
# Root-Cause Manufacturing Insights & Corrective Actions
# ---------------------------------------------------------
ROOT_CAUSE_INSIGHTS = {
    "Center": {
        "equipment": "Rapid Thermal Annealing (RTA) / Chemical Vapor Deposition (CVD) / CMP",
        "fab_stage": "FEOL Thermal / Deposition / Planarization",
        "mechanism": (
            "Thermal non-uniformity during rapid thermal annealing, gas stagnation near center showerhead "
            "in PECVD chamber, or center-driven CMP slurry over-accumulation causing dielectric erosion."
        ),
        "action": (
            "Inspect gas showerhead nozzles for center clogging; recalibrate center wafer chuck heating zones; "
            "adjust CMP retaining ring pressure profile."
        ),
        "disposition": "Engineering Hold -> Chamber Calibration -> Selective Edge-Die Salvage at Dicing",
        "severity": "Medium-High",
    },
    "Donut": {
        "equipment": "Plasma Etch (RIE) / Spin Coater / Thermal Susceptor",
        "fab_stage": "Lithography Spin-Coat / Plasma Etch",
        "mechanism": (
            "Radial thermal gradient across wafer susceptor during high-power etch, non-uniform RF plasma coupling, "
            "or photoresist dispense acceleration causing radial thickness striations (viscosity mismatch)."
        ),
        "action": (
            "Recalibrate RF impedance matching network; balance helium backside cooling gas pressure; "
            "optimize spin-coating acceleration and solvent vapor dry."
        ),
        "disposition": "Rework (Photoresist Strip & Recoat if pre-etch) or Inkless Die Filtering post-etch",
        "severity": "Medium",
    },
    "Edge-Loc": {
        "equipment": "Wafer Handling Robot / Mechanical Clamps / Edge Bead Removal (EBR)",
        "fab_stage": "Wafer Transport / Edge Bead Removal",
        "mechanism": (
            "Mechanical stress or micro-chipping from vacuum robotic end-effector fingers, wafer notch clamp pinching, "
            "or EBR chemical solvent overspray dripping onto active periphery dies."
        ),
        "action": (
            "Inspect robotic end-effector alignment and vacuum grip pressure; check cassette FOUP slot tolerances; "
            "re-align EBR dispense nozzle angle and solvent flow rate."
        ),
        "disposition": "Proceed to Backgrinding & Dicing -> Harvest Center Known Good Dies (KGD)",
        "severity": "Medium",
    },
    "Edge-Ring": {
        "equipment": "Plasma Etcher / Edge Exclusion Ring / CMP Polishing Head",
        "fab_stage": "RIE Plasma Etch / CMP",
        "mechanism": (
            "Plasma density fall-off at wafer boundaries, degraded quartz edge-exclusion focus ring, "
            "or polishing pad rebound and slurry hydrodynamics during Chemical Mechanical Planarization."
        ),
        "action": (
            "Replace degraded silicon/quartz focus rings; adjust edge multi-zone gas injection ratios; "
            "tune CMP outer air-bladder zone pressure."
        ),
        "disposition": "Harvest Inner Core Dies at Pick-and-Place -> Replace Focus Ring before Next Lot",
        "severity": "High",
    },
    "Loc": {
        "equipment": "Photolithography Stepper / Gas Delivery Showerhead",
        "fab_stage": "Photolithography / Chamber Deposition",
        "mechanism": (
            "Localized particulate contamination from chamber condensation droplet, or a physical pinhole/micro-defect "
            "on the photolithography reticle (photomask) transferring defects repeatedly."
        ),
        "action": (
            "Perform photomask reticle inspection and deep UV clean; verify chamber in-situ particle monitoring (ISPM); "
            "clean gas showerhead faceplate."
        ),
        "disposition": "Hold & Clean Reticle/Chamber -> Mask Out Bad Cluster in Inkless Wafer Map",
        "severity": "Medium",
    },
    "Random": {
        "equipment": "Cleanroom Air Handling (HVAC) / Wet Chemical Baths",
        "fab_stage": "Cleanroom Ambient / Wet Cleaning / Wafer Probe",
        "mechanism": (
            "Airborne micro-particulate contamination (>0.1 um) due to HEPA/ULPA filter degradation, "
            "particulates in liquid chemical baths, or erratic electrical probe needle contact resistance."
        ),
        "action": (
            "Verify cleanroom ISO Class 1 compliance and laminar airflow velocity; replace wet bench recirculating filters; "
            "clean and re-planarize electrical test probe card needles."
        ),
        "disposition": "Approve for Dicing -> Automated Pick-and-Place Skips Isolated Defective Dies",
        "severity": "Low-Medium",
    },
    "Scratch": {
        "equipment": "Robotic Transfer Arm / Wafer Cassette (FOUP) / CMP Slurry",
        "fab_stage": "Mechanical Handling / CMP",
        "mechanism": (
            "Physical mechanical abrasion from robotic arm transfer misalignment, wafer sliding in FOUP slots during transport, "
            "or large agglomerated abrasive silica/ceria grains dragged during CMP."
        ),
        "action": (
            "Re-teach robot arm kinematic transfer coordinates; inspect FOUP slot teeth for burrs; "
            "replace CMP slurry point-of-use filters to trap slurry agglomerations."
        ),
        "disposition": "Micro-Crack Inspection before Backgrinding (Risk of Wafer Breakage) -> Salvage Unscratched Dies",
        "severity": "High",
    },
    "Near-full": {
        "equipment": "Furnace / Lithography Exposure Source / Vacuum System",
        "fab_stage": "Line-Wide Critical Failure",
        "mechanism": (
            "Catastrophic fab line incident: extreme exposure dose/focus drift, severe furnace tube thermal runaway, "
            "vacuum breach during metallization, or wrong recipe script execution."
        ),
        "action": (
            "Immediate tool hold; inspect wafer exposure log file; verify furnace temperature thermocouple calibration; "
            "audit recipe version control."
        ),
        "disposition": "Immediate Quarantine & Lot Scrap (Packaging Cost Exceeds Die Recovery Value)",
        "severity": "Critical",
    },
    "none": {
        "equipment": "Baseline Fabrication Line (All Tools)",
        "fab_stage": "Completed FEOL & BEOL (Passed Wafer Sort)",
        "mechanism": (
            "Process operating within nominal Statistical Process Control (SPC) 6-sigma limits. "
            "High yield passing wafer with no systematic spatial defect signatures."
        ),
        "action": (
            "Release wafer batch to dicing and packaging assembly; maintain standard preventive maintenance (PM) schedules."
        ),
        "disposition": "Released -> Backgrinding -> Wafer Dicing -> Pick-and-Place Packaging -> Final Test",
        "severity": "Normal (Passing)",
    },
}

COLORMAPS = {
    "JET": cv2.COLORMAP_JET,
    "INFERNO": cv2.COLORMAP_INFERNO,
    "PLASMA": cv2.COLORMAP_PLASMA,
    "TURBO": cv2.COLORMAP_TURBO,
    "HOT": cv2.COLORMAP_HOT,
}

# Global model state loaded once at startup
app_state = {"model": None, "param_count": 0}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Loads the trained Keras model into memory at startup and warms up inference."""
    if MODEL_PATH.exists():
        model = tf.keras.models.load_model(str(MODEL_PATH))
        # Warm up prediction + Grad-CAM graph so first browser request is instant
        dummy = np.zeros((1, 64, 64, 3), dtype=np.float32)
        dummy[0, :, :, 0] = 1.0
        _ = model.predict(dummy, verbose=0)
        _ = make_gradcam_heatmap(dummy, model, last_conv_layer_name="conv2d_2", pred_index=0)
        app_state["model"] = model
        app_state["param_count"] = int(model.count_params())
        print(f"[Server] Loaded model from {MODEL_PATH} ({app_state['param_count']:,} params)")
    else:
        print(f"[Server] WARNING: Model not found at {MODEL_PATH}. Run `python src/train.py` first.")
    yield
    app_state["model"] = None


app = FastAPI(
    title="Semiconductor Wafer Defect Detection & Grad-CAM Studio",
    version="2.0.0",
    lifespan=lifespan,
)

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
if OUTPUTS_DIR.exists():
    app.mount("/outputs", StaticFiles(directory=str(OUTPUTS_DIR)), name="outputs")


# ---------------------------------------------------------
# Request Schemas
# ---------------------------------------------------------
class SyntheticRequest(BaseModel):
    defect_class: str = Field(default="Random Pattern")
    seed: int = Field(default=42, ge=0, le=999999)
    alpha: float = Field(default=0.55, ge=0.0, le=1.0)
    colormap: str = Field(default="JET")


class MatrixRequest(BaseModel):
    wafer_matrix: List[List[int]]
    alpha: float = Field(default=0.55, ge=0.0, le=1.0)
    colormap: str = Field(default="JET")
    ground_truth: Optional[str] = None


class UploadRequest(BaseModel):
    filename: str
    content_base64: str
    alpha: float = Field(default=0.55, ge=0.0, le=1.0)
    colormap: str = Field(default="JET")


# ---------------------------------------------------------
# Helpers
# ---------------------------------------------------------
def rgb_to_data_url(rgb_array: np.ndarray, scale: int = 320) -> str:
    """Upscale RGB image with nearest-neighbor and encode as base64 PNG data URL."""
    upscaled = cv2.resize(rgb_array, (scale, scale), interpolation=cv2.INTER_NEAREST)
    pil_img = Image.fromarray(upscaled)
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def run_wafer_inference(
    wafer_2d: np.ndarray,
    alpha: float = 0.55,
    colormap_name: str = "JET",
    ground_truth: Optional[str] = None,
) -> dict:
    """Runs CNN classification, Grad-CAM attribution, and die yield metrics."""
    model = app_state.get("model")
    if model is None:
        raise HTTPException(
            status_code=503,
            detail="Trained CNN model not loaded. Run `python src/train.py` first.",
        )

    wafer_2d = np.asarray(wafer_2d, dtype=np.uint8)
    if wafer_2d.shape != (64, 64):
        wafer_2d = cv2.resize(wafer_2d, (64, 64), interpolation=cv2.INTER_NEAREST)

    one_hot = one_hot_encode_wafers(wafer_2d)
    input_batch = np.expand_dims(one_hot, axis=0)

    probs = model.predict(input_batch, verbose=0)[0]
    pred_idx = int(np.argmax(probs))
    pred_class = DEFECT_CLASSES[pred_idx]
    confidence = float(probs[pred_idx])

    cmap = COLORMAPS.get(colormap_name.upper(), cv2.COLORMAP_JET)
    heatmap = make_gradcam_heatmap(
        input_batch, model, last_conv_layer_name="conv2d_2", pred_index=pred_idx
    )
    overlay = overlay_gradcam(wafer_2d, heatmap, alpha=alpha, colormap=cmap)

    # Pure heatmap masked to wafer disk for inspection
    hm_resized = cv2.resize(heatmap, (64, 64), interpolation=cv2.INTER_LINEAR)
    hm_uint8 = np.uint8(255 * np.clip(hm_resized, 0.0, 1.0))
    hm_color = cv2.cvtColor(cv2.applyColorMap(hm_uint8, cmap), cv2.COLOR_BGR2RGB)
    hm_color[wafer_2d == 0] = [22, 27, 34]

    total_dies = int(np.sum(wafer_2d > 0))
    passing_dies = int(np.sum(wafer_2d == 1))
    defective_dies = int(np.sum(wafer_2d == 2))
    defect_rate = (defective_dies / max(total_dies, 1)) * 100.0
    yield_pct = (passing_dies / max(total_dies, 1)) * 100.0

    probabilities = [
        {"class_name": cls_name, "probability": float(p)}
        for cls_name, p in zip(DEFECT_CLASSES, probs)
    ]

    return {
        "ground_truth": ground_truth,
        "predicted_class": pred_class,
        "confidence": confidence,
        "probabilities": probabilities,
        "stats": {
            "total_dies": total_dies,
            "passing_dies": passing_dies,
            "defective_dies": defective_dies,
            "defect_rate": round(defect_rate, 2),
            "yield_rate": round(yield_pct, 2),
        },
        "wafer_matrix": wafer_2d.tolist(),
        "wafer_image": rgb_to_data_url(wafer_to_rgb(wafer_2d), scale=320),
        "gradcam_image": rgb_to_data_url(overlay, scale=320),
        "heatmap_only_image": rgb_to_data_url(hm_color, scale=320),
        "insight": ROOT_CAUSE_INSIGHTS.get(pred_class, ROOT_CAUSE_INSIGHTS["none"]),
    }


# ---------------------------------------------------------
# Routes
# ---------------------------------------------------------
@app.get("/", response_class=HTMLResponse)
async def serve_index():
    index_file = STATIC_DIR / "index.html"
    if not index_file.exists():
        return HTMLResponse("<h1>Frontend not found. Ensure static/index.html exists.</h1>", status_code=404)
    return FileResponse(str(index_file))


@app.get("/api/health")
async def health_check():
    return {
        "status": "ready" if app_state["model"] is not None else "model_missing",
        "model_loaded": app_state["model"] is not None,
        "model_path": str(MODEL_PATH.name),
        "param_count": app_state["param_count"],
        "classes": DEFECT_CLASSES,
        "colormaps": list(COLORMAPS.keys()),
    }


@app.post("/api/predict/synthetic")
async def predict_synthetic(req: SyntheticRequest):
    if req.defect_class == "Random Pattern":
        rng = np.random.RandomState(req.seed)
        actual_class = str(rng.choice(DEFECT_CLASSES))
    elif req.defect_class in DEFECT_CLASSES:
        actual_class = req.defect_class
    else:
        raise HTTPException(status_code=400, detail=f"Invalid defect_class: {req.defect_class}")

    wafer = generate_single_synthetic_wafer(actual_class, img_size=(64, 64), seed=req.seed)
    return run_wafer_inference(
        wafer,
        alpha=req.alpha,
        colormap_name=req.colormap,
        ground_truth=actual_class,
    )


@app.post("/api/predict/matrix")
async def predict_matrix(req: MatrixRequest):
    arr = np.asarray(req.wafer_matrix, dtype=np.uint8)
    if arr.ndim != 2 or arr.shape[0] < 8 or arr.shape[1] < 8:
        raise HTTPException(status_code=400, detail="wafer_matrix must be a valid 2D grid.")
    arr = np.clip(arr, 0, 2)
    return run_wafer_inference(
        arr,
        alpha=req.alpha,
        colormap_name=req.colormap,
        ground_truth=req.ground_truth,
    )


@app.post("/api/predict/upload")
async def predict_upload(req: UploadRequest):
    try:
        b64_payload = req.content_base64
        if "," in b64_payload:
            b64_payload = b64_payload.split(",", 1)[1]
        raw_bytes = base64.b64decode(b64_payload)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid base64 payload: {exc}")

    fname = req.filename.lower()
    if fname.endswith(".npy"):
        try:
            raw_arr = np.load(io.BytesIO(raw_bytes), allow_pickle=False)
            if raw_arr.ndim > 2:
                raw_arr = raw_arr[0]
            wafer = cv2.resize(raw_arr.astype(np.uint8), (64, 64), interpolation=cv2.INTER_NEAREST)
            wafer = np.clip(wafer, 0, 2)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Failed to parse .npy array: {exc}")
    else:
        try:
            pil_img = Image.open(io.BytesIO(raw_bytes)).convert("L")
            img_arr = cv2.resize(np.array(pil_img), (64, 64), interpolation=cv2.INTER_NEAREST)
            wafer = np.zeros((64, 64), dtype=np.uint8)
            wafer[img_arr > 30] = 1
            wafer[img_arr > 180] = 2
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Failed to parse image file: {exc}")

    return run_wafer_inference(
        wafer,
        alpha=req.alpha,
        colormap_name=req.colormap,
        ground_truth=f"Uploaded ({req.filename})",
    )


@app.get("/api/gallery")
async def get_gallery():
    items = []
    for cls_name in DEFECT_CLASSES:
        sample = generate_single_synthetic_wafer(cls_name, img_size=(64, 64), seed=101)
        total_dies = int(np.sum(sample > 0))
        defective_dies = int(np.sum(sample == 2))
        items.append(
            {
                "class_name": cls_name,
                "image": rgb_to_data_url(wafer_to_rgb(sample), scale=220),
                "defect_rate": round((defective_dies / max(total_dies, 1)) * 100.0, 2),
                "insight": ROOT_CAUSE_INSIGHTS[cls_name],
            }
        )
    return {"items": items}


@app.get("/api/metrics")
async def get_metrics():
    report_text = ""
    if REPORT_PATH.exists():
        report_text = REPORT_PATH.read_text(encoding="utf-8")

    return {
        "report_text": report_text,
        "has_history_plot": (OUTPUTS_DIR / "training_history.png").exists(),
        "has_confusion_matrix": (OUTPUTS_DIR / "confusion_matrix.png").exists(),
        "history_url": "/outputs/training_history.png",
        "confusion_matrix_url": "/outputs/confusion_matrix.png",
    }


if __name__ == "__main__":
    print("=" * 65)
    print("  Semiconductor Wafer Defect Detection Web Studio (FastAPI)  ")
    print("  Open: http://localhost:8000                              ")
    print("=" * 65)
    uvicorn.run(app, host="127.0.0.1", port=8000)
