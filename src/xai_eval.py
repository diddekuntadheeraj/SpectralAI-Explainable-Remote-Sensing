import json
import time
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr

from . import config, db
from .dataset import MemmapEuroSATDataset
from .models import load_checkpoint
from .xai import (
    compute_gradcam,
    compute_gradient_shap,
    compute_integrated_gradients,
    compute_lime_multispectral,
)


def _cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    fa, fb = a.flatten(), b.flatten()
    na, nb = np.linalg.norm(fa), np.linalg.norm(fb)
    if na < 1e-8 or nb < 1e-8:
        return 0.0
    return float(np.dot(fa, fb) / (na * nb))


def _spearman_sim(a: np.ndarray, b: np.ndarray) -> float:
    r = spearmanr(a.flatten(), b.flatten()).statistic
    return 0.0 if np.isnan(r) else float(r)


def deletion_insertion_auc(
    model: torch.nn.Module,
    x: torch.Tensor,
    saliency: np.ndarray,
    target_class: int,
    steps: int = 8,
) -> Dict[str, float]:
    """Compute Insertion AUC (higher=better) and Deletion AUC (lower=better)."""
    model.eval()
    h, w = saliency.shape
    order = np.argsort(-saliency.flatten())
    total_px = h * w
    baseline = x.mean(dim=(1, 2), keepdim=True).expand_as(x)  # (C, H, W)

    del_batches, ins_batches = [], []
    for k in range(steps + 1):
        frac = k / steps
        n_top = int(round(frac * total_px))
        mask_flat = np.ones(total_px, dtype=np.float32)
        if n_top > 0:
            mask_flat[order[:n_top]] = 0.0
        del_mask = torch.from_numpy(mask_flat.reshape(1, h, w))
        ins_mask = 1.0 - del_mask

        del_batches.append(x * del_mask + baseline * (1.0 - del_mask))
        ins_batches.append(x * ins_mask + baseline * (1.0 - ins_mask))

    with torch.no_grad():
        del_p = torch.softmax(model(torch.stack(del_batches).to(config.DEVICE)), dim=1)[:, target_class].cpu().numpy()
        ins_p = torch.softmax(model(torch.stack(ins_batches).to(config.DEVICE)), dim=1)[:, target_class].cpu().numpy()

    xs = np.linspace(0.0, 1.0, steps + 1)
    return {
        "deletion_auc": float(np.trapezoid(del_p, xs)),
        "insertion_auc": float(np.trapezoid(ins_p, xs)),
    }


def evaluate_xai_faithfulness_and_stability(
    ckpt_name: str = "cnn_best.pt",
    n_samples: int = 30,
    noise_std: float = 0.03,
) -> pd.DataFrame:
    """Benchmark Grad-CAM, Integrated Gradients, LIME, and GradientSHAP on the same fixed test subset."""
    config.set_seed(config.SEED)
    model, ckpt = load_checkpoint(ckpt_name)
    run_name = ckpt.get("run_name", "cnn")
    test_ds = MemmapEuroSATDataset("test", augment=False)
    train_ds = MemmapEuroSATDataset("train", augment=False)
    bg = torch.stack([train_ds[i][0] for i in range(0, min(len(train_ds), 300), 15)])

    # Stratified fixed indices (3 per class = 30 samples)
    per_cls = max(1, n_samples // config.NUM_CLASSES)
    indices: List[int] = []
    for cls_idx in range(config.NUM_CLASSES):
        cls_positions = np.where(test_ds.y == cls_idx)[0]
        indices.extend(cls_positions[:per_cls].tolist())

    rng = torch.Generator().manual_seed(config.SEED)
    stats = {
        m: {"del": [], "ins": [], "cos": [], "spear": [], "ms": []}
        for m in ["Grad-CAM", "Integrated Gradients", "LIME", "GradientSHAP"]
    }

    for idx in indices:
        x, _ = test_ds[idx]
        eps = torch.randn(x.shape, generator=rng) * noise_std
        x_noisy = torch.clamp(x + eps, 0.0, 1.0)

        with torch.no_grad():
            target = int(model(x.unsqueeze(0).to(config.DEVICE)).argmax(dim=1).item())

        # 1. Grad-CAM
        t0 = time.perf_counter()
        g1, _, _ = compute_gradcam(model, x, target_class=target)
        dt = (time.perf_counter() - t0) * 1000.0
        g2, _, _ = compute_gradcam(model, x_noisy, target_class=target)
        auc_g = deletion_insertion_auc(model, x, g1, target)
        stats["Grad-CAM"]["del"].append(auc_g["deletion_auc"])
        stats["Grad-CAM"]["ins"].append(auc_g["insertion_auc"])
        stats["Grad-CAM"]["cos"].append(_cosine_sim(g1, g2))
        stats["Grad-CAM"]["spear"].append(_spearman_sim(g1, g2))
        stats["Grad-CAM"]["ms"].append(dt)

        # 2. Integrated Gradients
        t0 = time.perf_counter()
        ig1 = compute_integrated_gradients(model, x, target_class=target, n_steps=16)["spatial_map"]
        dt = (time.perf_counter() - t0) * 1000.0
        ig2 = compute_integrated_gradients(model, x_noisy, target_class=target, n_steps=16)["spatial_map"]
        auc_ig = deletion_insertion_auc(model, x, ig1, target)
        stats["Integrated Gradients"]["del"].append(auc_ig["deletion_auc"])
        stats["Integrated Gradients"]["ins"].append(auc_ig["insertion_auc"])
        stats["Integrated Gradients"]["cos"].append(_cosine_sim(ig1, ig2))
        stats["Integrated Gradients"]["spear"].append(_spearman_sim(ig1, ig2))
        stats["Integrated Gradients"]["ms"].append(dt)

        # 3. LIME (13-band)
        t0 = time.perf_counter()
        l1 = compute_lime_multispectral(model, x, target_class=target, num_samples=96)["spatial_map"]
        dt = (time.perf_counter() - t0) * 1000.0
        l2 = compute_lime_multispectral(model, x_noisy, target_class=target, num_samples=96)["spatial_map"]
        auc_l = deletion_insertion_auc(model, x, l1, target)
        stats["LIME"]["del"].append(auc_l["deletion_auc"])
        stats["LIME"]["ins"].append(auc_l["insertion_auc"])
        stats["LIME"]["cos"].append(_cosine_sim(l1, l2))
        stats["LIME"]["spear"].append(_spearman_sim(l1, l2))
        stats["LIME"]["ms"].append(dt)

        # 4. GradientSHAP
        t0 = time.perf_counter()
        s1 = compute_gradient_shap(model, x, bg, target_class=target, n_samples=6)["spatial_map"]
        dt = (time.perf_counter() - t0) * 1000.0
        s2 = compute_gradient_shap(model, x_noisy, bg, target_class=target, n_samples=6)["spatial_map"]
        auc_s = deletion_insertion_auc(model, x, s1, target)
        stats["GradientSHAP"]["del"].append(auc_s["deletion_auc"])
        stats["GradientSHAP"]["ins"].append(auc_s["insertion_auc"])
        stats["GradientSHAP"]["cos"].append(_cosine_sim(s1, s2))
        stats["GradientSHAP"]["spear"].append(_spearman_sim(s1, s2))
        stats["GradientSHAP"]["ms"].append(dt)

    rows = []
    for method, d in stats.items():
        rows.append(
            {
                "model_name": run_name.upper(),
                "method": method,
                "deletion_auc": round(float(np.mean(d["del"])), 4),
                "insertion_auc": round(float(np.mean(d["ins"])), 4),
                "stability_cosine": round(float(np.mean(d["cos"])), 4),
                "stability_spearman": round(float(np.mean(d["spear"])), 4),
                "ms_per_image": round(float(np.mean(d["ms"])), 2),
                "sample_count": len(indices),
            }
        )
    df = pd.DataFrame(rows)
    df.to_csv(config.RESULTS_DIR / f"{run_name}_xai_benchmark.csv", index=False)
    db.log_xai_metrics(rows)

    # Plot XAI Faithfulness & Stability comparison
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    x_pos = np.arange(len(df))
    axes[0].bar(x_pos - 0.18, df["insertion_auc"], 0.35, label="Insertion AUC (↑)")
    axes[0].bar(x_pos + 0.18, df["deletion_auc"], 0.35, label="Deletion AUC (↓)")
    axes[0].set_xticks(x_pos)
    axes[0].set_xticklabels(df["method"], rotation=15, ha="right", fontsize=8)
    axes[0].set_ylim(0, 1.05)
    axes[0].set_title(f"{run_name.upper()} XAI Faithfulness")
    axes[0].legend()
    axes[0].grid(axis="y", alpha=0.3)

    axes[1].bar(x_pos - 0.18, df["stability_cosine"], 0.35, label="Stability Cosine (↑)")
    axes[1].bar(x_pos + 0.18, df["stability_spearman"], 0.35, label="Stability Spearman (↑)")
    axes[1].set_xticks(x_pos)
    axes[1].set_xticklabels(df["method"], rotation=15, ha="right", fontsize=8)
    axes[1].set_ylim(0, 1.05)
    axes[1].set_title(f"{run_name.upper()} Perturbation Stability (σ={noise_std})")
    axes[1].legend()
    axes[1].grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(config.PLOTS_DIR / f"{run_name}_xai_benchmark.png", dpi=150)
    plt.close(fig)
    print(df.to_string(index=False))
    return df


def evaluate_robustness_and_domain_shift(ckpt_name: str = "cnn_best.pt") -> Dict:
    """
    Evaluate sensor noise robustness, spectral-group drop sensitivity,
    and simulated atmospheric/seasonal domain shift on the held-out test set.
    """
    config.set_seed(config.SEED)
    model, ckpt = load_checkpoint(ckpt_name)
    run_name = ckpt.get("run_name", "cnn")
    test_ds = MemmapEuroSATDataset("test", augment=False)
    loader = torch.utils.data.DataLoader(test_ds, batch_size=config.BATCH_SIZE, shuffle=False)

    # 1. Gaussian sensor noise sweep
    noise_rows = []
    for std in [0.0, 0.01, 0.03, 0.05, 0.10]:
        correct, total = 0, 0
        with torch.no_grad():
            for x, y in loader:
                x = x.to(config.DEVICE)
                if std > 0:
                    x = torch.clamp(x + torch.randn_like(x) * std, 0.0, 1.0)
                pred = model(x).argmax(dim=1).cpu()
                correct += int((pred == y).sum().item())
                total += y.numel()
        noise_rows.append({"noise_std": std, "accuracy": round(correct / max(total, 1), 4)})

    # 2. Spectral band-group drop ablation (simulating sensor band failure / importance check)
    band_groups = {
        "All 13 bands (clean)": [],
        "Drop VIS (B01-B04)": [0, 1, 2, 3],
        "Drop RedEdge (B05-B07)": [4, 5, 6],
        "Drop NIR (B08, B8A)": [7, 8],
        "Drop SWIR (B11, B12)": [11, 12],
    }
    group_rows = []
    for label, drop_idx in band_groups.items():
        correct, total = 0, 0
        with torch.no_grad():
            for x, y in loader:
                x = x.to(config.DEVICE).clone()
                if drop_idx:
                    x[:, drop_idx, :, :] = 0.0
                pred = model(x).argmax(dim=1).cpu()
                correct += int((pred == y).sum().item())
                total += y.numel()
        group_rows.append({"condition": label, "accuracy": round(correct / max(total, 1), 4)})

    # 3. Simulated atmospheric/seasonal domain shift (VIS haze + NIR vegetation phenology shift)
    shift_conditions = [
        ("Clean test (source domain)", 0.0, 1.0, 1.0),
        ("Mild haze + phenology shift", 0.08, 0.90, 1.08),
        ("Strong seasonal/haze shift", 0.15, 0.80, 1.15),
    ]
    shift_rows = []
    for label, vis_haze, nir_scale, swir_scale in shift_conditions:
        correct, total = 0, 0
        with torch.no_grad():
            for x, y in loader:
                x = x.to(config.DEVICE).clone()
                if vis_haze > 0:
                    x[:, :4] = torch.clamp(x[:, :4] + vis_haze, 0.0, 1.0)
                    x[:, 7:9] = torch.clamp(x[:, 7:9] * nir_scale, 0.0, 1.0)
                    x[:, 11:13] = torch.clamp(x[:, 11:13] * swir_scale, 0.0, 1.0)
                pred = model(x).argmax(dim=1).cpu()
                correct += int((pred == y).sum().item())
                total += y.numel()
        shift_rows.append({"shift_regime": label, "accuracy": round(correct / max(total, 1), 4)})

    out = {
        "run_name": run_name,
        "noise_robustness": noise_rows,
        "band_group_drop": group_rows,
        "simulated_domain_shift": shift_rows,
        "limitation_note": (
            "EuroSAT-MS distributed in class folders does not include tile-level geographic "
            "coordinates for a true regional holdout; therefore domain shift is evaluated via "
            "controlled spectral/atmospheric perturbations rather than cross-region testing."
        ),
    }
    (config.RESULTS_DIR / f"{run_name}_robustness.json").write_text(json.dumps(out, indent=2))
    pd.DataFrame(noise_rows).to_csv(config.RESULTS_DIR / f"{run_name}_noise_robustness.csv", index=False)
    pd.DataFrame(group_rows).to_csv(config.RESULTS_DIR / f"{run_name}_band_drop.csv", index=False)

    # Plot noise & band drop summary
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot([r["noise_std"] for r in noise_rows], [r["accuracy"] for r in noise_rows], marker="o")
    axes[0].set_xlabel("Gaussian Noise σ")
    axes[0].set_ylabel("Test Accuracy")
    axes[0].set_ylim(0, 1.05)
    axes[0].set_title(f"{run_name.upper()} Sensor Noise Robustness")
    axes[0].grid(alpha=0.3)

    axes[1].barh([r["condition"] for r in group_rows], [r["accuracy"] for r in group_rows], color="#2b6cb0")
    axes[1].set_xlim(0, 1.05)
    axes[1].set_xlabel("Test Accuracy")
    axes[1].set_title(f"{run_name.upper()} Spectral Band-Group Drop")
    axes[1].grid(axis="x", alpha=0.3)

    plt.tight_layout()
    plt.savefig(config.PLOTS_DIR / f"{run_name}_robustness.png", dpi=150)
    plt.close(fig)
    return out
