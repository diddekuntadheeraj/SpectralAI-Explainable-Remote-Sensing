import json
import sys
from pathlib import Path
from typing import Optional

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from fastapi import Depends, FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from src import auth, config, db, reports
from src.counterfactuals import run_concept_counterfactual
from src.dataset import MemmapEuroSATDataset, load_band_stats, render_composite_png
from src.models import load_checkpoint
from src.vision_analysis import analyze_tensor_bundle, decode_uploaded_image
from src.xai import (
    compute_gradcam,
    compute_gradient_shap,
    compute_integrated_gradients,
    compute_lime_multispectral,
    compute_spectral_fingerprint,
    pil_to_b64,
    render_heatmap_overlay_b64,
)
from src.xai_eval import deletion_insertion_auc

app = FastAPI(
    title="SpectralAI — Spectral-Spatial Explainable Remote Sensing API",
    description="FastAPI + PyTorch + OpenCV backend for 13-band EuroSAT-MS & external image analysis",
    version="3.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/artifacts", StaticFiles(directory=str(config.OUTPUT_DIR)), name="artifacts")
vendor_dir = config.ROOT / "frontend" / "vendor"
vendor_dir.mkdir(parents=True, exist_ok=True)
app.mount("/vendor", StaticFiles(directory=str(vendor_dir)), name="vendor")

_CACHE = {"models": {}, "test_ds": None, "train_bg": None}


def _get_model(ckpt_key: str = "cnn"):
    ckpt_name = ckpt_key if ckpt_key.endswith(".pt") else f"{ckpt_key.lower()}_best.pt"
    if ckpt_name not in _CACHE["models"]:
        if not (config.MODEL_DIR / ckpt_name).exists():
            raise HTTPException(status_code=404, detail=f"Checkpoint {ckpt_name} not trained yet.")
        _CACHE["models"][ckpt_name] = load_checkpoint(ckpt_name)
    return _CACHE["models"][ckpt_name]


def _get_test_ds() -> MemmapEuroSATDataset:
    if _CACHE["test_ds"] is None:
        _CACHE["test_ds"] = MemmapEuroSATDataset("test", augment=False)
    return _CACHE["test_ds"]


def _get_train_bg() -> torch.Tensor:
    if _CACHE["train_bg"] is None:
        train_ds = MemmapEuroSATDataset("train", augment=False)
        _CACHE["train_bg"] = torch.stack([train_ds[i][0] for i in range(0, min(len(train_ds), 320), 16)])
    return _CACHE["train_bg"]


class LoginRequest(BaseModel):
    username: str
    password: str


class ExplainRequest(BaseModel):
    test_index: int
    arch: str = "cnn"
    include_lime: bool = True
    include_shap: bool = True


class CounterfactualRequest(BaseModel):
    test_index: int
    arch: str = "cnn"
    target_class: Optional[str] = None
    intervention_strength: float = 1.0


@app.get("/")
def serve_dashboard():
    html_path = config.ROOT / "frontend" / "index.html"
    if not html_path.exists():
        raise HTTPException(status_code=404, detail="Frontend index.html not found.")
    return FileResponse(str(html_path))


@app.get("/src/App.jsx")
def serve_app_jsx():
    jsx_path = config.ROOT / "frontend" / "src" / "App.jsx"
    if not jsx_path.exists():
        raise HTTPException(status_code=404, detail="Frontend App.jsx not found.")
    return FileResponse(str(jsx_path), media_type="application/javascript")


@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "device": config.DEVICE,
        "available_models": [p.name for p in config.MODEL_DIR.glob("*.pt")],
        "api_key_configured": bool(config.SPECTRALAI_API_KEY),
    }


@app.post("/api/auth/login")
def login(req: LoginRequest):
    if not auth.authenticate_user(req.username, req.password):
        raise HTTPException(status_code=401, detail="Invalid username or password.")
    token = auth.create_token(req.username)
    return {
        "access_token": token,
        "token_type": "bearer",
        "username": req.username,
        "api_key_hint": config.SPECTRALAI_API_KEY[:8] + "..." if config.SPECTRALAI_API_KEY else "",
    }


@app.get("/api/auth/me")
def whoami(client: str = Depends(auth.require_client_auth)):
    return {"authenticated_as": client}


@app.get("/api/overview")
def get_overview():
    audit_file = config.RESULTS_DIR / "dataset_audit.json"
    audit = json.loads(audit_file.read_text()) if audit_file.exists() else {}

    comp_file = config.RESULTS_DIR / "model_comparison.csv"
    comparison = pd.read_csv(comp_file).to_dict(orient="records") if comp_file.exists() else []

    metrics_by_model = {}
    for run in ["cnn", "vit", "cnn_rgb"]:
        mfile = config.RESULTS_DIR / f"{run}_metrics.json"
        if mfile.exists():
            metrics_by_model[run] = json.loads(mfile.read_text())

    return {
        "dataset_audit": audit,
        "model_comparison": comparison,
        "metrics_by_model": metrics_by_model,
        "traceability": db.fetch_table("traceability", limit=50),
        "experiments": db.fetch_table("experiments", limit=20),
        "band_info": config.BAND_INFO,
        "classes": config.CLASSES,
    }


@app.get("/api/dataset/stats")
def dataset_stats():
    audit_file = config.RESULTS_DIR / "dataset_audit.json"
    audit = json.loads(audit_file.read_text()) if audit_file.exists() else {}
    band_stats = load_band_stats() if config.BAND_STATS_FILE.exists() else {}
    cache_files = [
        {"name": p.name, "size_mb": round(p.stat().st_size / (1024 * 1024), 2)}
        for p in config.CACHE_DIR.glob("*")
    ]
    return {"audit": audit, "band_stats": band_stats, "cache_files": cache_files}


@app.get("/api/samples")
def list_samples(
    arch: str = "cnn",
    class_name: Optional[str] = None,
    correct_only: Optional[bool] = None,
    limit: int = 30,
):
    if not (config.CACHE_DIR / "cache_meta.json").exists():
        return {"samples": [], "total_matching": 0, "cache_ready": False}
    pred_file = config.RESULTS_DIR / f"{arch}_test_predictions.csv"
    if not pred_file.exists():
        ds = _get_test_ds()
        df = ds.meta_df.copy()
        df["test_index"] = np.arange(len(df))
    else:
        df = pd.read_csv(pred_file)

    if class_name and class_name != "ALL":
        df = df[df["class_name"] == class_name]
    if correct_only is True and "correct" in df.columns:
        df = df[df["correct"] == True]
    elif correct_only is False and "correct" in df.columns:
        df = df[df["correct"] == False]

    total_matching = int(len(df))
    if len(df) > limit:
        step = max(1, len(df) // limit)
        df = df.iloc[::step].head(limit)

    ds = _get_test_ds()
    items = []
    for _, row in df.iterrows():
        t_idx = int(row["test_index"])
        x, _ = ds[t_idx]
        items.append(
            {
                "test_index": t_idx,
                "sample_id": str(row["sample_id"]),
                "true_class": str(row["class_name"]),
                "pred_class": str(row["pred_class"]) if "pred_class" in row else str(row["class_name"]),
                "correct": bool(row["correct"]) if "correct" in row else True,
                "confidence": round(float(row["confidence"]), 4) if "confidence" in row else None,
                "rgb_thumb": pil_to_b64(render_composite_png(x.numpy(), "rgb")),
            }
        )
    return {"samples": items, "total_matching": total_matching}


@app.get("/api/sample/{test_index}")
def inspect_sample(test_index: int):
    ds = _get_test_ds()
    if test_index < 0 or test_index >= len(ds):
        raise HTTPException(status_code=404, detail="test_index out of range")
    x, _ = ds[test_index]
    x_np = x.numpy()
    row = ds.meta_df.iloc[test_index]

    composites = {
        mode: pil_to_b64(render_composite_png(x_np, mode))
        for mode in ["rgb", "false_color", "swir", "ndvi"]
    }

    predictions = {}
    primary_model = None
    for arch in ["cnn", "vit"]:
        if (config.MODEL_DIR / f"{arch}_best.pt").exists():
            model, ckpt = _get_model(arch)
            if primary_model is None:
                primary_model = model
            with torch.no_grad():
                det = model.forward_details(x.unsqueeze(0).to(config.DEVICE))
                probs = torch.softmax(det["logits"], dim=1)[0].cpu().numpy()
                pred_idx = int(np.argmax(probs))
                entropy = float(-np.sum(probs * np.log(np.clip(probs, 1e-8, 1.0))))
                predictions[arch] = {
                    "predicted_class": ckpt["class_names"][pred_idx],
                    "confidence": round(float(probs[pred_idx]), 4),
                    "entropy": round(entropy, 4),
                    "probabilities": {
                        ckpt["class_names"][i]: round(float(probs[i]), 4)
                        for i in range(len(ckpt["class_names"]))
                    },
                    "band_weights": (
                        [round(float(w), 5) for w in det["band_weights"][0].cpu().numpy()]
                        if "band_weights" in det
                        else None
                    ),
                }

    return {
        "test_index": test_index,
        "sample_id": str(row["sample_id"]),
        "true_class": str(row["class_name"]),
        "composites": composites,
        "fingerprint": compute_spectral_fingerprint(x_np, model=primary_model),
        "predictions": predictions,
    }


@app.post("/api/analyze-test/{test_index}")
def analyze_test_tile(test_index: int, arch: str = "cnn", client: str = Depends(auth.require_client_auth)):
    """Run full live prediction + OpenCV segmentation + bounding boxes + XAI on a EuroSAT-MS test tile."""
    ds = _get_test_ds()
    if test_index < 0 or test_index >= len(ds):
        raise HTTPException(status_code=404, detail="test_index out of range")
    model, ckpt = _get_model(arch)
    x, _ = ds[test_index]
    row = ds.meta_df.iloc[test_index]
    hr = F.interpolate(x.unsqueeze(0), size=(256, 256), mode="bilinear", align_corners=False)[0]
    rgb_256 = np.clip(np.transpose(hr.numpy()[config.RGB_BAND_INDICES], (1, 2, 0)) * 255.0, 0, 255).astype(np.uint8)
    result = analyze_tensor_bundle(
        model=model,
        class_names=ckpt["class_names"],
        tensor_64=x,
        hr_tensor_256=hr,
        rgb_256=rgb_256,
        band_count=13,
        input_mode="13-band Sentinel-2 (EuroSAT-MS)",
        available_bands=[f"{b['name']} ({b['label']}, {b['wavelength_nm']}nm)" for b in config.BAND_INFO],
        filename=str(row["sample_id"]),
    )
    result["true_class"] = str(row["class_name"])
    analysis_id = db.log_analysis(f"test_tile:{client}", result)
    result["analysis_id"] = analysis_id
    return result


@app.post("/api/upload")
@app.post("/api/v1/analyze")
async def upload_and_analyze(
    file: UploadFile = File(...),
    arch: str = Query(default="cnn"),
    client: str = Depends(auth.require_client_auth),
):
    """
    Live AI analysis endpoint for external applications & dashboard uploads.
    Supports 13-band Sentinel-2 GeoTIFF/NumPy AND standard RGB images (PNG/JPG/BMP/TIFF).
    Authenticates via Bearer token or X-API-Key header.
    """
    raw_bytes = await file.read()
    try:
        decoded = decode_uploaded_image(file.filename or "upload.png", raw_bytes)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    ckpt_key = "cnn_rgb" if decoded["band_count"] == 3 else arch
    model, ckpt = _get_model(ckpt_key)
    result = analyze_tensor_bundle(
        model=model,
        class_names=ckpt["class_names"],
        tensor_64=decoded["tensor"],
        hr_tensor_256=decoded["hr_tensor"],
        rgb_256=decoded["rgb_256"],
        band_count=decoded["band_count"],
        input_mode=decoded["input_mode"],
        available_bands=decoded["available_bands"],
        filename=file.filename or "upload",
    )
    analysis_id = db.log_analysis(f"upload:{client}", result)
    result["analysis_id"] = analysis_id
    return result


@app.post("/api/explain")
def explain_sample(req: ExplainRequest):
    ds = _get_test_ds()
    if req.test_index < 0 or req.test_index >= len(ds):
        raise HTTPException(status_code=404, detail="test_index out of range")
    model, ckpt = _get_model(req.arch)
    x, _ = ds[req.test_index]
    rgb_img = render_composite_png(x.numpy(), "rgb")

    gcam, pred_idx, probs = compute_gradcam(model, x)
    gcam_auc = deletion_insertion_auc(model, x, gcam, pred_idx, steps=8)

    ig_res = compute_integrated_gradients(model, x, target_class=pred_idx, n_steps=20)
    ig_auc = deletion_insertion_auc(model, x, ig_res["spatial_map"], pred_idx, steps=8)

    methods = {
        "gradcam": {
            "overlay_b64": render_heatmap_overlay_b64(rgb_img, gcam),
            **{k: round(v, 4) for k, v in gcam_auc.items()},
        },
        "integrated_gradients": {
            "overlay_b64": render_heatmap_overlay_b64(rgb_img, ig_res["spatial_map"]),
            "band_share": ig_res["band_share"],
            "band_signed": ig_res["band_signed"],
            **{k: round(v, 4) for k, v in ig_auc.items()},
        },
    }

    if req.include_lime:
        lime_res = compute_lime_multispectral(model, x, target_class=pred_idx, num_samples=120)
        lime_auc = deletion_insertion_auc(model, x, lime_res["spatial_map"], pred_idx, steps=8)
        methods["lime"] = {
            "overlay_b64": render_heatmap_overlay_b64(rgb_img, lime_res["spatial_map"]),
            "superpixels": lime_res["superpixels"],
            **{k: round(v, 4) for k, v in lime_auc.items()},
        }

    if req.include_shap:
        bg = _get_train_bg()
        shap_res = compute_gradient_shap(model, x, bg, target_class=pred_idx, n_samples=6)
        shap_auc = deletion_insertion_auc(model, x, shap_res["spatial_map"], pred_idx, steps=8)
        methods["shap"] = {
            "overlay_b64": render_heatmap_overlay_b64(rgb_img, shap_res["spatial_map"]),
            "band_share": shap_res["band_share"],
            **{k: round(v, 4) for k, v in shap_auc.items()},
        }

    return {
        "test_index": req.test_index,
        "arch": req.arch,
        "predicted_class": ckpt["class_names"][pred_idx],
        "confidence": round(float(probs[pred_idx]), 4),
        "band_names": config.BAND_NAMES,
        "methods": methods,
    }


@app.post("/api/counterfactual")
def counterfactual_endpoint(req: CounterfactualRequest):
    ds = _get_test_ds()
    if req.test_index < 0 or req.test_index >= len(ds):
        raise HTTPException(status_code=404, detail="test_index out of range")
    _get_model(req.arch)
    x, _ = ds[req.test_index]
    sid = str(ds.meta_df.iloc[req.test_index]["sample_id"])
    tgt_idx = config.CLASSES.index(req.target_class) if req.target_class in config.CLASSES else None
    return run_concept_counterfactual(
        ckpt_name=f"{req.arch}_best.pt",
        x=x,
        sample_id=sid,
        target_class=tgt_idx,
        intervention_strength=req.intervention_strength,
    )


@app.get("/api/xai-benchmark")
def get_xai_benchmark():
    benchmarks, robustness = {}, {}
    for arch in ["cnn", "vit"]:
        bfile = config.RESULTS_DIR / f"{arch}_xai_benchmark.csv"
        if bfile.exists():
            benchmarks[arch] = pd.read_csv(bfile).to_dict(orient="records")
        rfile = config.RESULTS_DIR / f"{arch}_robustness.json"
        if rfile.exists():
            robustness[arch] = json.loads(rfile.read_text())
    return {"benchmarks": benchmarks, "robustness": robustness}


@app.get("/api/concepts")
def get_concepts(arch: str = "cnn"):
    lib_file = config.RESULTS_DIR / f"{arch}_concept_library.json"
    graph_file = config.RESULTS_DIR / f"{arch}_concept_graph.json"
    cf_file = config.RESULTS_DIR / "counterfactual_examples.json"
    return {
        "library": json.loads(lib_file.read_text()) if lib_file.exists() else None,
        "graph": json.loads(graph_file.read_text()) if graph_file.exists() else None,
        "counterfactual_examples": json.loads(cf_file.read_text()) if cf_file.exists() else [],
        "recent_counterfactual_logs": db.fetch_table("counterfactual_logs", limit=20),
    }


@app.get("/api/analyses")
def list_analyses():
    return {"analyses": db.fetch_table("analysis_history", limit=30)}


@app.get("/api/sample-files")
def list_sample_files():
    """List ready-to-test 13-band Sentinel-2 and RGB sample images."""
    sample_dir = config.ROOT / "test_samples"
    if not sample_dir.exists():
        return {"files": []}
    files = []
    for p in sorted(sample_dir.iterdir()):
        if p.is_file() and p.suffix.lower() in {".tif", ".tiff", ".png", ".jpg", ".jpeg", ".npy"}:
            files.append(
                {
                    "name": p.name,
                    "size_kb": round(p.stat().st_size / 1024.0, 1),
                    "kind": "13-Band Sentinel-2" if "13band" in p.name.lower() else "RGB Image",
                    "download_url": f"/api/sample-files/{p.name}",
                }
            )
    return {"files": files}


@app.get("/api/sample-files/{filename}")
def download_sample_file(filename: str):
    """Download a sample test image safely from test_samples/."""
    sample_dir = (config.ROOT / "test_samples").resolve()
    target = (sample_dir / Path(filename).name).resolve()
    if target.parent != sample_dir or not target.is_file():
        raise HTTPException(status_code=404, detail="Sample file not found.")
    return FileResponse(str(target), filename=target.name)


@app.get("/api/reports/download")
def download_project_report(format: str = Query(default="html")):
    content, media_type, fname = reports.build_project_report(format)
    return Response(
        content=content,
        media_type=media_type,
        headers={"Content-Disposition": f'attachment; filename="{fname}"'},
    )


@app.get("/api/reports/analysis/{analysis_id}")
def download_single_analysis_report(analysis_id: int, format: str = Query(default="html")):
    rec = db.get_analysis_by_id(analysis_id)
    if rec is None:
        raise HTTPException(status_code=404, detail="Analysis record not found")
    content, media_type, fname = reports.build_single_analysis_report(rec, format)
    return Response(
        content=content,
        media_type=media_type,
        headers={"Content-Disposition": f'attachment; filename="{fname}"'},
    )


if __name__ == "__main__":
    import argparse
    import uvicorn

    parser = argparse.ArgumentParser(description="Start SpectralAI FastAPI server")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    uvicorn.run(app, host=args.host, port=args.port)
