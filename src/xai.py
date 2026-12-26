import base64
import io
import time
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from captum.attr import GradientShap, IntegratedGradients
from PIL import Image

from . import config
from .dataset import (
    MemmapEuroSATDataset,
    denormalize_to_reflectance,
    load_band_stats,
    render_composite_png,
)
from .models import load_checkpoint


def _normalize_map(arr: np.ndarray) -> np.ndarray:
    arr = np.maximum(arr, 0.0)
    mx = float(arr.max())
    if mx > 1e-8:
        arr = arr / mx
    return arr.astype(np.float32)


def compute_gradcam(
    model: torch.nn.Module,
    x: torch.Tensor,
    target_class: Optional[int] = None,
) -> Tuple[np.ndarray, int, np.ndarray]:
    """Compute Grad-CAM spatial map (H, W) for either SpectralSpatialCNN or LightweightSpectralViT."""
    model.eval()
    x_in = x.unsqueeze(0).to(config.DEVICE) if x.ndim == 3 else x.to(config.DEVICE)
    x_in = x_in.clone().detach().requires_grad_(True)

    activations: List[torch.Tensor] = []
    gradients: List[torch.Tensor] = []

    if hasattr(model, "spatial_target_layer"):
        def fwd_hook(_, __, output):
            activations.append(output)

        def bwd_hook(_, __, grad_output):
            gradients.append(grad_output[0])

        h1 = model.spatial_target_layer.register_forward_hook(fwd_hook)
        h2 = model.spatial_target_layer.register_full_backward_hook(bwd_hook)
        try:
            details = model.forward_details(x_in)
            logits = details["logits"]
            probs = torch.softmax(logits, dim=1)[0].detach().cpu().numpy()
            pred = int(logits.argmax(dim=1).item()) if target_class is None else int(target_class)
            model.zero_grad()
            logits[0, pred].backward()
            act = activations[0][0]      # (C, h, w)
            grad = gradients[0][0]       # (C, h, w)
        finally:
            h1.remove()
            h2.remove()
    else:
        details = model.forward_details(x_in)
        patch_grid = details["patch_grid"]
        patch_grid.retain_grad()
        logits = details["logits"]
        probs = torch.softmax(logits, dim=1)[0].detach().cpu().numpy()
        pred = int(logits.argmax(dim=1).item()) if target_class is None else int(target_class)
        model.zero_grad()
        logits[0, pred].backward()
        act = patch_grid[0]
        grad = patch_grid.grad[0]

    weights = grad.mean(dim=(1, 2), keepdim=True)
    cam = torch.relu((weights * act).sum(dim=0))
    cam_up = F.interpolate(
        cam.unsqueeze(0).unsqueeze(0),
        size=(x_in.shape[2], x_in.shape[3]),
        mode="bilinear",
        align_corners=False,
    )[0, 0].detach().cpu().numpy()
    return _normalize_map(cam_up), pred, probs


def compute_integrated_gradients(
    model: torch.nn.Module,
    x: torch.Tensor,
    target_class: Optional[int] = None,
    n_steps: int = 24,
) -> Dict:
    """Compute Integrated Gradients spatial map and per-band spectral importance."""
    model.eval()
    x_in = x.unsqueeze(0).to(config.DEVICE) if x.ndim == 3 else x.to(config.DEVICE)
    with torch.no_grad():
        logits = model(x_in)
        pred = int(logits.argmax(dim=1).item()) if target_class is None else int(target_class)

    ig = IntegratedGradients(model)
    baseline = torch.zeros_like(x_in)
    attr = ig.attribute(x_in, baselines=baseline, target=pred, n_steps=n_steps)
    attr_np = attr[0].detach().cpu().numpy()  # (C, H, W)

    spatial = _normalize_map(np.abs(attr_np).sum(axis=0))
    band_abs = np.abs(attr_np).sum(axis=(1, 2))
    band_share = (band_abs / (band_abs.sum() + 1e-8)).tolist()
    band_signed = attr_np.sum(axis=(1, 2)).tolist()
    return {
        "spatial_map": spatial,
        "band_share": [round(float(v), 5) for v in band_share],
        "band_signed": [round(float(v), 5) for v in band_signed],
        "target_class": pred,
    }


def compute_gradient_shap(
    model: torch.nn.Module,
    x: torch.Tensor,
    background: torch.Tensor,
    target_class: Optional[int] = None,
    n_samples: int = 8,
) -> Dict:
    """Compute GradientSHAP spatial and per-band attributions across all 13 bands."""
    model.eval()
    x_in = x.unsqueeze(0).to(config.DEVICE) if x.ndim == 3 else x.to(config.DEVICE)
    bg = background.to(config.DEVICE)
    with torch.no_grad():
        logits = model(x_in)
        pred = int(logits.argmax(dim=1).item()) if target_class is None else int(target_class)

    gs = GradientShap(model)
    attr = gs.attribute(x_in, baselines=bg, target=pred, n_samples=n_samples, stdevs=0.02)
    attr_np = attr[0].detach().cpu().numpy()
    spatial = _normalize_map(np.abs(attr_np).sum(axis=0))
    band_abs = np.abs(attr_np).sum(axis=(1, 2))
    band_share = (band_abs / (band_abs.sum() + 1e-8)).tolist()
    return {
        "spatial_map": spatial,
        "band_share": [round(float(v), 5) for v in band_share],
        "target_class": pred,
    }


def _superpixel_segments(seg_img: np.ndarray, n_segments: int = 24, compactness: float = 0.35) -> np.ndarray:
    """Pure-NumPy spectral-spatial superpixel segmentation (SLIC-style Lloyd K-Means)."""
    h, w, c = seg_img.shape
    yy, xx = np.mgrid[0:h, 0:w]
    feats = np.concatenate(
        [
            seg_img.reshape(-1, c),
            (yy.reshape(-1, 1) / max(h, 1)) * compactness,
            (xx.reshape(-1, 1) / max(w, 1)) * compactness,
        ],
        axis=1,
    ).astype(np.float32)

    rng = np.random.default_rng(config.SEED)
    k = min(n_segments, feats.shape[0])
    centers = feats[rng.choice(feats.shape[0], size=k, replace=False)].copy()
    labels = np.zeros(feats.shape[0], dtype=np.int32)
    for _ in range(18):
        dists = ((feats[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
        new_labels = np.argmin(dists, axis=1)
        if np.array_equal(new_labels, labels):
            break
        labels = new_labels
        for j in range(k):
            mask = labels == j
            if np.any(mask):
                centers[j] = feats[mask].mean(axis=0)
    return labels.reshape(h, w)


def compute_lime_multispectral(
    model: torch.nn.Module,
    x: torch.Tensor,
    target_class: Optional[int] = None,
    num_samples: int = 160,
    n_segments: int = 24,
) -> Dict:
    """
    13-band native LIME: segments the false-color+RGB composite into superpixels
    and perturbs all 13 bands simultaneously to fit a local weighted Ridge surrogate.
    """
    model.eval()
    x_np = x.detach().cpu().numpy()  # (13, H, W)
    if x_np.shape[0] >= 8:
        seg_img = np.transpose(x_np[[7, 3, 2]], (1, 2, 0))
    else:
        seg_img = np.transpose(x_np[:3], (1, 2, 0))
    segments = _superpixel_segments(seg_img.astype(np.float32), n_segments=n_segments)
    n_sp = int(segments.max() + 1)

    with torch.no_grad():
        logits = model(x.unsqueeze(0).to(config.DEVICE))
        pred = int(logits.argmax(dim=1).item()) if target_class is None else int(target_class)

    rng = np.random.default_rng(config.SEED)
    # Perturbation masks z in {0, 1}^n_sp
    masks = rng.integers(0, 2, size=(num_samples, n_sp))
    masks[0] = 1  # Original unperturbed sample

    # Baseline fill: per-band channel mean of the patch
    band_mean = x_np.mean(axis=(1, 2), keepdims=True)
    perturbed = np.empty((num_samples, x_np.shape[0], x_np.shape[1], x_np.shape[2]), dtype=np.float32)
    for i in range(num_samples):
        keep = np.isin(segments, np.where(masks[i] == 1)[0]).astype(np.float32)[None, :, :]
        perturbed[i] = x_np * keep + band_mean * (1.0 - keep)

    probs = []
    with torch.no_grad():
        for start in range(0, num_samples, 32):
            batch = torch.from_numpy(perturbed[start : start + 32]).to(config.DEVICE)
            p = torch.softmax(model(batch), dim=1)[:, pred].cpu().numpy()
            probs.append(p)
    y_target = np.concatenate(probs, axis=0)

    # Exponential kernel distance on binary masks
    dists = np.sqrt(np.sum((masks - 1.0) ** 2, axis=1) / max(n_sp, 1))
    weights = np.exp(-(dists ** 2) / 0.25)

    # Weighted Ridge surrogate with intercept: (X^T W X + alpha I) beta = X^T W y
    X_aug = np.concatenate([np.ones((masks.shape[0], 1), dtype=np.float64), masks.astype(np.float64)], axis=1)
    Xw = X_aug * weights[:, None]
    reg_eye = np.eye(X_aug.shape[1], dtype=np.float64)
    reg_eye[0, 0] = 0.0  # Do not regularize intercept
    beta = np.linalg.solve(Xw.T @ X_aug + 1.0 * reg_eye, Xw.T @ y_target.astype(np.float64))
    sp_weights = beta[1:]

    spatial = np.zeros((x_np.shape[1], x_np.shape[2]), dtype=np.float32)
    for sp_id in range(n_sp):
        spatial[segments == sp_id] = max(0.0, float(sp_weights[sp_id]))
    return {
        "spatial_map": _normalize_map(spatial),
        "superpixels": n_sp,
        "target_class": pred,
    }


def compute_spectral_fingerprint(
    norm_arr: np.ndarray,
    model: Optional[torch.nn.Module] = None,
) -> Dict:
    """Compute 13-band spectral reflectance statistics, learned band attention, and NDVI/NDWI/NDBI."""
    stats = load_band_stats()
    raw = denormalize_to_reflectance(norm_arr, stats)
    band_means = raw.mean(axis=(1, 2)).tolist()
    band_stds = raw.std(axis=(1, 2)).tolist()
    norm_means = norm_arr.mean(axis=(1, 2)).tolist()

    nir, red, green, swir1 = raw[7], raw[3], raw[2], raw[11]
    ndvi = float(np.mean((nir - red) / (nir + red + 1e-6)))
    ndwi = float(np.mean((green - nir) / (green + nir + 1e-6)))
    ndbi = float(np.mean((swir1 - nir) / (swir1 + nir + 1e-6)))

    band_attention = None
    if model is not None:
        with torch.no_grad():
            t = torch.from_numpy(norm_arr).unsqueeze(0).to(config.DEVICE)
            det = model.forward_details(t)
            if "band_weights" in det:
                band_attention = [round(float(v), 5) for v in det["band_weights"][0].cpu().numpy()]

    return {
        "band_names": config.BAND_NAMES,
        "wavelengths_nm": [b["wavelength_nm"] for b in config.BAND_INFO],
        "raw_band_mean": [round(float(v), 2) for v in band_means],
        "raw_band_std": [round(float(v), 2) for v in band_stds],
        "norm_band_mean": [round(float(v), 4) for v in norm_means],
        "band_attention": band_attention,
        "indices": {
            "NDVI": round(ndvi, 4),
            "NDWI": round(ndwi, 4),
            "NDBI": round(ndbi, 4),
        },
    }


def render_heatmap_overlay_b64(base_rgb: Image.Image, heatmap: np.ndarray, alpha: float = 0.52) -> str:
    """Overlay a [0,1] heatmap onto a PIL RGB image and return a base64 PNG data URL."""
    cmap = plt.get_cmap("inferno")
    rgba = (cmap(np.clip(heatmap, 0.0, 1.0)) * 255).astype(np.uint8)
    heat_img = Image.fromarray(rgba[:, :, :3], mode="RGB").resize(base_rgb.size, Image.BILINEAR)
    blended = Image.blend(base_rgb.convert("RGB"), heat_img, alpha=alpha)
    buf = io.BytesIO()
    blended.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def pil_to_b64(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def run_representative_xai(ckpt_name: str = "cnn_best.pt") -> List[Dict]:
    """Generate side-by-side XAI visualizations on representative correct & incorrect test samples."""
    model, ckpt = load_checkpoint(ckpt_name)
    run_name = ckpt.get("run_name", "cnn")
    test_ds = MemmapEuroSATDataset("test", augment=False)
    train_ds = MemmapEuroSATDataset("train", augment=False)
    bg = torch.stack([train_ds[i][0] for i in range(0, min(len(train_ds), 400), 20)])

    pred_file = config.RESULTS_DIR / f"{run_name}_test_predictions.csv"
    pred_df = pd.read_csv(pred_file)

    selected_rows = []
    # 1 high-confidence correct sample for 4 diverse classes + 2 misclassified samples
    for cls in ["Forest", "River", "Residential", "AnnualCrop"]:
        sub = pred_df[(pred_df["class_name"] == cls) & (pred_df["correct"] == True)].sort_values(
            "confidence", ascending=False
        )
        if len(sub):
            selected_rows.append(sub.iloc[0])
    wrong = pred_df[pred_df["correct"] == False].sort_values("confidence", ascending=False)
    for idx in range(min(2, len(wrong))):
        selected_rows.append(wrong.iloc[idx])

    records = []
    for row in selected_rows:
        t_idx = int(row["test_index"])
        x, y = test_ds[t_idx]
        x_np = x.numpy()
        rgb_img = render_composite_png(x_np, "rgb")
        fc_img = render_composite_png(x_np, "false_color")

        t0 = time.perf_counter()
        gcam, pred, probs = compute_gradcam(model, x)
        t_gcam = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        ig_res = compute_integrated_gradients(model, x, target_class=pred, n_steps=20)
        t_ig = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        lime_res = compute_lime_multispectral(model, x, target_class=pred, num_samples=120)
        t_lime = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        shap_res = compute_gradient_shap(model, x, bg, target_class=pred, n_samples=6)
        t_shap = (time.perf_counter() - t0) * 1000.0

        fig, axes = plt.subplots(1, 6, figsize=(18, 3.3))
        axes[0].imshow(rgb_img); axes[0].set_title(f"RGB\nTrue: {row['class_name']}")
        axes[1].imshow(fc_img); axes[1].set_title(f"False Color\nPred: {config.CLASSES[pred]} ({probs[pred]:.2f})")
        axes[2].imshow(rgb_img); axes[2].imshow(gcam, cmap="inferno", alpha=0.55); axes[2].set_title("Grad-CAM")
        axes[3].imshow(rgb_img); axes[3].imshow(ig_res["spatial_map"], cmap="inferno", alpha=0.55); axes[3].set_title("Integrated Gradients")
        axes[4].imshow(rgb_img); axes[4].imshow(lime_res["spatial_map"], cmap="inferno", alpha=0.55); axes[4].set_title("LIME (13-band)")
        axes[5].imshow(rgb_img); axes[5].imshow(shap_res["spatial_map"], cmap="inferno", alpha=0.55); axes[5].set_title("GradientSHAP")
        for ax in axes:
            ax.axis("off")
        plt.tight_layout()
        out_png = config.EXPLANATIONS_DIR / f"{run_name}_{row['sample_id']}_comparison.png"
        plt.savefig(out_png, dpi=150)
        plt.close(fig)

        records.append(
            {
                "sample_id": row["sample_id"],
                "test_index": t_idx,
                "true_class": row["class_name"],
                "pred_class": config.CLASSES[pred],
                "correct": bool(row["correct"]),
                "confidence": round(float(probs[pred]), 4),
                "top_ig_bands": sorted(
                    zip(config.BAND_NAMES, ig_res["band_share"]),
                    key=lambda kv: kv[1],
                    reverse=True,
                )[:3],
                "timings_ms": {
                    "gradcam": round(t_gcam, 2),
                    "integrated_gradients": round(t_ig, 2),
                    "lime": round(t_lime, 2),
                    "shap": round(t_shap, 2),
                },
                "figure": str(out_png),
            }
        )
    return records
