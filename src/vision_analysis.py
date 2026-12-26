import base64
import io
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import tifffile
import torch
import torch.nn.functional as F
from PIL import Image

from . import config
from .dataset import load_band_stats, normalize_raw_bands, render_composite_png
from .xai import (
    compute_gradcam,
    compute_integrated_gradients,
    compute_spectral_fingerprint,
    pil_to_b64,
    render_heatmap_overlay_b64,
)

# Distinct RGB palette per EuroSAT land-cover class for segmentation & bounding boxes
CLASS_COLORS_RGB: Dict[str, Tuple[int, int, int]] = {
    "AnnualCrop": (234, 179, 8),
    "Forest": (22, 163, 74),
    "HerbaceousVegetation": (132, 204, 22),
    "Highway": (148, 163, 184),
    "Industrial": (239, 68, 68),
    "Pasture": (74, 222, 128),
    "PermanentCrop": (249, 115, 22),
    "Residential": (244, 63, 94),
    "River": (14, 165, 233),
    "SeaLake": (37, 99, 235),
}


def _np_rgb_to_b64(rgb_uint8: np.ndarray) -> str:
    pil = Image.fromarray(rgb_uint8, mode="RGB")
    buf = io.BytesIO()
    pil.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def decode_uploaded_image(filename: str, raw_bytes: bytes) -> Dict:
    """
    Decode an uploaded image from external apps:
    - 13-band Sentinel-2 GeoTIFF (.tif/.tiff) or NumPy (.npy) -> (13, H, W) normalized [0,1]
    - Standard RGB / grayscale images (.png, .jpg, .jpeg, .webp, .bmp, 3-band .tif) -> (3, H, W) [0,1]
    """
    suffix = Path(filename or "").suffix.lower()
    stats = load_band_stats()

    if suffix in {".tif", ".tiff"}:
        arr = tifffile.imread(io.BytesIO(raw_bytes)).astype(np.float32)
        if arr.ndim == 2:
            arr = np.stack([arr, arr, arr], axis=0)
        if arr.ndim != 3:
            raise ValueError(f"Unsupported TIFF dimensions: shape={arr.shape}")
        if arr.shape[0] not in (3, 13) and arr.shape[-1] in (3, 13):
            arr = np.transpose(arr, (2, 0, 1))
        if arr.shape[0] == 13:
            norm = normalize_raw_bands(arr, stats, config.IMAGE_SIZE)
            raw_hr = arr
            if raw_hr.shape[1] < 128:
                t = torch.from_numpy(normalize_raw_bands(arr, stats, 256))
                vis_hr = np.clip(np.transpose(t.numpy()[config.RGB_BAND_INDICES], (1, 2, 0)) * 255.0, 0, 255).astype(np.uint8)
            else:
                norm_hr = normalize_raw_bands(arr, stats, 256)
                vis_hr = np.clip(np.transpose(norm_hr[config.RGB_BAND_INDICES], (1, 2, 0)) * 255.0, 0, 255).astype(np.uint8)
            return {
                "tensor": torch.from_numpy(norm).float(),
                "hr_tensor": torch.from_numpy(normalize_raw_bands(arr, stats, 256)).float(),
                "rgb_256": vis_hr,
                "band_count": 13,
                "input_mode": "13-band Sentinel-2",
                "available_bands": [f"{b['name']} ({b['label']}, {b['wavelength_nm']}nm)" for b in config.BAND_INFO],
                "model_arch_key": "cnn",
            }
        if arr.shape[0] == 3:
            mx = float(arr.max())
            rgb01 = arr / (mx if mx > 1.5 else 1.0)
            rgb01 = np.clip(rgb01, 0.0, 1.0)
            t_64 = F.interpolate(torch.from_numpy(rgb01).unsqueeze(0), size=(config.IMAGE_SIZE, config.IMAGE_SIZE), mode="bilinear", align_corners=False)[0]
            t_256 = F.interpolate(torch.from_numpy(rgb01).unsqueeze(0), size=(256, 256), mode="bilinear", align_corners=False)[0]
            vis_hr = np.clip(np.transpose(t_256.numpy(), (1, 2, 0)) * 255.0, 0, 255).astype(np.uint8)
            return {
                "tensor": t_64.float(),
                "hr_tensor": t_256.float(),
                "rgb_256": vis_hr,
                "band_count": 3,
                "input_mode": "RGB-3band",
                "available_bands": ["B04 (Red, 665nm)", "B03 (Green, 560nm)", "B02 (Blue, 490nm)"],
                "model_arch_key": "cnn_rgb",
            }
        raise ValueError(f"TIFF has {arr.shape[0]} channels; expected 13-band Sentinel-2 or 3-band RGB.")

    if suffix == ".npy":
        arr = np.load(io.BytesIO(raw_bytes)).astype(np.float32)
        if arr.ndim != 3:
            raise ValueError(f"Unsupported .npy shape {arr.shape}; expected 3D tensor.")
        if arr.shape[0] not in (3, 13) and arr.shape[-1] in (3, 13):
            arr = np.transpose(arr, (2, 0, 1))
        if arr.shape[0] == 13:
            if arr.max() > 1.5:
                norm_64 = normalize_raw_bands(arr, stats, config.IMAGE_SIZE)
                norm_256 = normalize_raw_bands(arr, stats, 256)
            else:
                t_in = torch.from_numpy(np.clip(arr, 0.0, 1.0)).unsqueeze(0)
                norm_64 = F.interpolate(t_in, size=(config.IMAGE_SIZE, config.IMAGE_SIZE), mode="bilinear", align_corners=False)[0].numpy()
                norm_256 = F.interpolate(t_in, size=(256, 256), mode="bilinear", align_corners=False)[0].numpy()
            vis_hr = np.clip(np.transpose(norm_256[config.RGB_BAND_INDICES], (1, 2, 0)) * 255.0, 0, 255).astype(np.uint8)
            return {
                "tensor": torch.from_numpy(norm_64).float(),
                "hr_tensor": torch.from_numpy(norm_256).float(),
                "rgb_256": vis_hr,
                "band_count": 13,
                "input_mode": "13-band Sentinel-2 (.npy)",
                "available_bands": [f"{b['name']} ({b['label']}, {b['wavelength_nm']}nm)" for b in config.BAND_INFO],
                "model_arch_key": "cnn",
            }
        if arr.shape[0] == 3:
            rgb01 = np.clip(arr / (255.0 if arr.max() > 1.5 else 1.0), 0.0, 1.0)
            t_64 = F.interpolate(torch.from_numpy(rgb01).unsqueeze(0), size=(config.IMAGE_SIZE, config.IMAGE_SIZE), mode="bilinear", align_corners=False)[0]
            t_256 = F.interpolate(torch.from_numpy(rgb01).unsqueeze(0), size=(256, 256), mode="bilinear", align_corners=False)[0]
            vis_hr = np.clip(np.transpose(t_256.numpy(), (1, 2, 0)) * 255.0, 0, 255).astype(np.uint8)
            return {
                "tensor": t_64.float(),
                "hr_tensor": t_256.float(),
                "rgb_256": vis_hr,
                "band_count": 3,
                "input_mode": "RGB-3band (.npy)",
                "available_bands": ["B04 (Red, 665nm)", "B03 (Green, 560nm)", "B02 (Blue, 490nm)"],
                "model_arch_key": "cnn_rgb",
            }
        raise ValueError(f".npy array has {arr.shape[0]} channels; expected 13 or 3.")

    # Standard image formats decoded via OpenCV (PNG, JPG, WEBP, BMP)
    buf = np.frombuffer(raw_bytes, dtype=np.uint8)
    bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f"Could not decode uploaded file '{filename}' as an image or GeoTIFF.")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    rgb_256 = cv2.resize(rgb, (256, 256), interpolation=cv2.INTER_AREA)
    rgb_64 = cv2.resize(rgb, (config.IMAGE_SIZE, config.IMAGE_SIZE), interpolation=cv2.INTER_AREA)
    t_64 = torch.from_numpy(np.transpose(rgb_64.astype(np.float32) / 255.0, (2, 0, 1)))
    t_256 = torch.from_numpy(np.transpose(rgb_256.astype(np.float32) / 255.0, (2, 0, 1)))
    return {
        "tensor": t_64.float(),
        "hr_tensor": t_256.float(),
        "rgb_256": rgb_256,
        "band_count": 3,
        "input_mode": "RGB-3band",
        "available_bands": ["B04 (Red, 665nm)", "B03 (Green, 560nm)", "B02 (Blue, 490nm)"],
        "model_arch_key": "cnn_rgb",
    }


def compute_segmentation_and_detections(
    model: torch.nn.Module,
    hr_tensor: torch.Tensor,
    rgb_256: np.ndarray,
    gradcam_64: np.ndarray,
    class_names: List[str],
    grid_steps: int = 4,
) -> Dict:
    """
    Generate real PyTorch + OpenCV spatial segmentation mask and region bounding-box detections
    by evaluating sliding patches on the 256x256 input tensor and combining with Grad-CAM contours.
    """
    model.eval()
    c, h, w = hr_tensor.shape  # (C, 256, 256)
    win = 128
    stride = (h - win) // max(1, grid_steps - 1)  # 42px stride -> 4x4 = 16 patches

    patches = []
    coords = []
    for row in range(grid_steps):
        y0 = min(h - win, row * stride)
        for col in range(grid_steps):
            x0 = min(w - win, col * stride)
            crop = hr_tensor[:, y0 : y0 + win, x0 : x0 + win].unsqueeze(0)
            crop_64 = F.interpolate(crop, size=(config.IMAGE_SIZE, config.IMAGE_SIZE), mode="bilinear", align_corners=False)
            patches.append(crop_64[0])
            coords.append((x0, y0, x0 + win, y0 + win))

    batch = torch.stack(patches).to(config.DEVICE)
    with torch.no_grad():
        probs = torch.softmax(model(batch), dim=1).cpu().numpy()  # (16, 10)

    # Accumulate spatial probability map across overlapping windows
    prob_canvas = np.zeros((len(class_names), h, w), dtype=np.float32)
    weight_canvas = np.zeros((1, h, w), dtype=np.float32)
    for idx, (x0, y0, x1, y1) in enumerate(coords):
        prob_canvas[:, y0:y1, x0:x1] += probs[idx][:, None, None]
        weight_canvas[:, y0:y1, x0:x1] += 1.0

    prob_canvas /= np.maximum(weight_canvas, 1e-6)
    # Smooth probability maps with OpenCV for clean region boundaries
    for cls_i in range(len(class_names)):
        prob_canvas[cls_i] = cv2.GaussianBlur(prob_canvas[cls_i], (21, 21), sigmaX=7.0)

    seg_ids = np.argmax(prob_canvas, axis=0)  # (256, 256)
    mask_rgb = np.zeros((h, w, 3), dtype=np.uint8)
    class_area_pct: Dict[str, float] = {}
    total_px = float(h * w)

    for cls_i, cls_name in enumerate(class_names):
        m = (seg_ids == cls_i)
        cnt = int(m.sum())
        if cnt > 0:
            pct = round((cnt / total_px) * 100.0, 2)
            class_area_pct[cls_name] = pct
            mask_rgb[m] = CLASS_COLORS_RGB.get(cls_name, (180, 180, 180))

    seg_overlay = cv2.addWeighted(rgb_256, 0.56, mask_rgb, 0.44, 0)

    # Object / region proposals from (1) Grad-CAM high-saliency contours + (2) segmentation class regions
    proposals: List[Tuple[int, int, int, int, str]] = []
    cam_256 = cv2.resize(gradcam_64, (w, h), interpolation=cv2.INTER_CUBIC)
    cam_thresh = (cam_256 >= max(0.38, float(np.percentile(cam_256, 72)))).astype(np.uint8) * 255
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
    cam_clean = cv2.morphologyEx(cam_thresh, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(cam_clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for cnt in contours:
        bx, by, bw, bh = cv2.boundingRect(cnt)
        if bw * bh >= 400:
            proposals.append((bx, by, bw, bh, "Grad-CAM Salient Region"))

    for cls_i, cls_name in enumerate(class_names):
        if class_area_pct.get(cls_name, 0.0) < 4.0:
            continue
        cls_bin = ((seg_ids == cls_i).astype(np.uint8)) * 255
        cls_bin = cv2.morphologyEx(cls_bin, cv2.MORPH_OPEN, kernel)
        c2, _ = cv2.findContours(cls_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in c2:
            bx, by, bw, bh = cv2.boundingRect(cnt)
            if bw * bh >= 650 and len(proposals) < 12:
                proposals.append((bx, by, bw, bh, "Segmentation Region"))

    # Deduplicate overlapping boxes (IoU > 0.55) and classify each cropped box with PyTorch
    def _iou(a, b) -> float:
        ax1, ay1, aw, ah = a[:4]
        bx1, by1, bw, bh = b[:4]
        ix1, iy1 = max(ax1, bx1), max(ay1, by1)
        ix2, iy2 = min(ax1 + aw, bx1 + bw), min(ay1 + ah, by1 + bh)
        inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
        union = aw * ah + bw * bh - inter
        return inter / max(union, 1e-6)

    kept: List[Tuple[int, int, int, int, str]] = []
    for prop in sorted(proposals, key=lambda p: p[2] * p[3], reverse=True):
        if all(_iou(prop, k) < 0.55 for k in kept):
            kept.append(prop)
        if len(kept) >= 6:
            break

    det_img = rgb_256.copy()
    detections = []
    if kept:
        box_tensors = []
        for bx, by, bw, bh, _ in kept:
            crop = hr_tensor[:, by : by + bh, bx : bx + bw].unsqueeze(0)
            crop_64 = F.interpolate(crop, size=(config.IMAGE_SIZE, config.IMAGE_SIZE), mode="bilinear", align_corners=False)[0]
            box_tensors.append(crop_64)
        with torch.no_grad():
            box_probs = torch.softmax(model(torch.stack(box_tensors).to(config.DEVICE)), dim=1).cpu().numpy()

        for idx, (bx, by, bw, bh, source) in enumerate(kept):
            cls_idx = int(np.argmax(box_probs[idx]))
            conf = float(box_probs[idx, cls_idx])
            label = class_names[cls_idx]
            color = CLASS_COLORS_RGB.get(label, (59, 130, 246))
            cv2.rectangle(det_img, (bx, by), (bx + bw, by + bh), color, 2)
            tag = f"{label} {conf * 100:.0f}%"
            (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
            ty = max(by - 4, th + 4)
            cv2.rectangle(det_img, (bx, ty - th - 4), (bx + tw + 6, ty + 2), color, -1)
            cv2.putText(det_img, tag, (bx + 3, ty - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
            detections.append(
                {
                    "id": idx + 1,
                    "label": label,
                    "confidence": round(conf, 4),
                    "bbox": [int(bx), int(by), int(bw), int(bh)],
                    "area_pct": round((bw * bh / total_px) * 100.0, 2),
                    "source": source,
                }
            )

    legend = [
        {
            "class_name": k,
            "area_pct": v,
            "color": f"rgb({CLASS_COLORS_RGB[k][0]},{CLASS_COLORS_RGB[k][1]},{CLASS_COLORS_RGB[k][2]})",
        }
        for k, v in sorted(class_area_pct.items(), key=lambda kv: kv[1], reverse=True)
    ]

    return {
        "segmentation": {
            "mask_b64": _np_rgb_to_b64(mask_rgb),
            "overlay_b64": _np_rgb_to_b64(seg_overlay),
            "class_area_pct": class_area_pct,
            "legend": legend,
        },
        "detections": {
            "overlay_b64": _np_rgb_to_b64(det_img),
            "boxes": detections,
        },
    }


def analyze_tensor_bundle(
    model: torch.nn.Module,
    class_names: List[str],
    tensor_64: torch.Tensor,
    hr_tensor_256: torch.Tensor,
    rgb_256: np.ndarray,
    band_count: int,
    input_mode: str,
    available_bands: List[str],
    filename: str,
) -> Dict:
    """Run full live prediction + Grad-CAM + IG + OpenCV segmentation + bounding boxes."""
    x_np = tensor_64.numpy()
    rgb_pil = Image.fromarray(rgb_256, mode="RGB")

    gcam, pred_idx, probs = compute_gradcam(model, tensor_64)
    ig_res = compute_integrated_gradients(model, tensor_64, target_class=pred_idx, n_steps=16)

    entropy = float(-np.sum(probs * np.log(np.clip(probs, 1e-8, 1.0))))
    seg_det = compute_segmentation_and_detections(model, hr_tensor_256, rgb_256, gcam, class_names)

    composites = {"rgb": _np_rgb_to_b64(rgb_256)}
    if band_count == 13:
        composites["false_color"] = pil_to_b64(render_composite_png(x_np, "false_color").resize((256, 256), Image.BILINEAR))
        composites["swir"] = pil_to_b64(render_composite_png(x_np, "swir").resize((256, 256), Image.BILINEAR))
        composites["ndvi"] = pil_to_b64(render_composite_png(x_np, "ndvi").resize((256, 256), Image.BILINEAR))
        fingerprint = compute_spectral_fingerprint(x_np, model=model)
    else:
        band_means = x_np.mean(axis=(1, 2)).tolist()
        fingerprint = {
            "band_names": ["B04 (Red)", "B03 (Green)", "B02 (Blue)"],
            "wavelengths_nm": [665, 560, 490],
            "norm_band_mean": [round(float(v), 4) for v in band_means],
            "raw_band_mean": [round(float(v * 255.0), 1) for v in band_means],
            "indices": {"Note": "NDVI/NDWI/NDBI require NIR/SWIR bands (13-band GeoTIFF)"},
        }

    return {
        "filename": filename,
        "band_count": band_count,
        "input_mode": input_mode,
        "available_bands": available_bands,
        "predicted_class": class_names[pred_idx],
        "confidence": round(float(probs[pred_idx]), 4),
        "entropy": round(entropy, 4),
        "probabilities": {class_names[i]: round(float(probs[i]), 4) for i in range(len(class_names))},
        "composites": composites,
        "xai": {
            "gradcam_b64": render_heatmap_overlay_b64(rgb_pil, gcam),
            "ig_b64": render_heatmap_overlay_b64(rgb_pil, ig_res["spatial_map"]),
            "band_share": ig_res["band_share"],
            "band_labels": config.BAND_NAMES if band_count == 13 else ["B04 (Red)", "B03 (Green)", "B02 (Blue)"],
        },
        "segmentation": seg_det["segmentation"],
        "detections": seg_det["detections"],
        "fingerprint": fingerprint,
    }
