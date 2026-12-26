import json
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

from . import config, db
from .dataset import MemmapEuroSATDataset
from .models import count_parameters, load_checkpoint


def compute_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 10) -> float:
    """Compute Expected Calibration Error (ECE)."""
    confidences = np.max(probs, axis=1)
    predictions = np.argmax(probs, axis=1)
    accuracies = (predictions == labels).astype(np.float32)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        mask = (confidences > bins[i]) & (confidences <= bins[i + 1])
        if np.any(mask):
            ece += (np.sum(mask) / len(labels)) * abs(float(np.mean(accuracies[mask])) - float(np.mean(confidences[mask])))
    return float(ece)


def evaluate_checkpoint(ckpt_name: str = "cnn_best.pt", train_meta: Dict = None) -> Dict:
    """Evaluate a saved checkpoint once on the held-out test set and store metrics/plots."""
    model, ckpt = load_checkpoint(ckpt_name)
    run_name = ckpt.get("run_name", ckpt_name.replace("_best.pt", ""))
    if train_meta is None:
        meta_file = config.RESULTS_DIR / f"{run_name}_train_meta.json"
        if meta_file.exists():
            train_meta = json.loads(meta_file.read_text())
    band_indices = ckpt.get("band_indices", list(range(config.IN_CHANNELS)))
    class_names = ckpt["class_names"]

    test_ds = MemmapEuroSATDataset(
        "test",
        augment=False,
        band_indices=band_indices if len(band_indices) != config.IN_CHANNELS else None,
    )
    loader = torch.utils.data.DataLoader(
        test_ds, batch_size=config.BATCH_SIZE, shuffle=False, num_workers=0
    )

    all_probs, all_preds, all_labels = [], [], []
    all_band_weights = []
    with torch.no_grad():
        for x, y in loader:
            x = x.to(config.DEVICE)
            details = model.forward_details(x)
            probs = torch.softmax(details["logits"], dim=1).cpu().numpy()
            all_probs.append(probs)
            all_preds.extend(np.argmax(probs, axis=1).tolist())
            all_labels.extend(y.numpy().tolist())
            if "band_weights" in details:
                all_band_weights.append(details["band_weights"].cpu().numpy())

    probs_arr = np.concatenate(all_probs, axis=0)
    labels_arr = np.array(all_labels, dtype=np.int64)
    preds_arr = np.array(all_preds, dtype=np.int64)

    acc = float(accuracy_score(labels_arr, preds_arr))
    macro_f1 = float(f1_score(labels_arr, preds_arr, average="macro"))
    weighted_f1 = float(f1_score(labels_arr, preds_arr, average="weighted"))
    ece = compute_ece(probs_arr, labels_arr)
    entropies = -np.sum(probs_arr * np.log(np.clip(probs_arr, 1e-8, 1.0)), axis=1)
    mean_entropy = float(np.mean(entropies))

    report_dict = classification_report(
        labels_arr, preds_arr, target_names=class_names, output_dict=True, zero_division=0
    )
    pd.DataFrame(report_dict).T.to_csv(config.RESULTS_DIR / f"{run_name}_classification_report.csv")

    cm = confusion_matrix(labels_arr, preds_arr)
    np.savetxt(config.RESULTS_DIR / f"{run_name}_confusion_matrix.csv", cm, delimiter=",", fmt="%d")

    # Save per-sample test predictions for inspection & XAI workbench
    pred_df = test_ds.meta_df.copy()
    pred_df["test_index"] = np.arange(len(pred_df))
    pred_df["true_label"] = labels_arr
    pred_df["pred_label"] = preds_arr
    pred_df["pred_class"] = [class_names[i] for i in preds_arr]
    pred_df["correct"] = (labels_arr == preds_arr)
    pred_df["confidence"] = np.max(probs_arr, axis=1)
    pred_df["entropy"] = entropies
    pred_df.to_csv(config.RESULTS_DIR / f"{run_name}_test_predictions.csv", index=False)

    # Save mean band attention weights if 13-band model
    mean_band_weights = None
    if all_band_weights and len(band_indices) == config.IN_CHANNELS:
        bw = np.concatenate(all_band_weights, axis=0).mean(axis=0)
        mean_band_weights = {b: round(float(w), 5) for b, w in zip(config.BAND_NAMES, bw)}

    # Plot normalized confusion matrix
    cm_norm = cm.astype(np.float32) / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(class_names)))
    ax.set_yticks(range(len(class_names)))
    ax.set_xticklabels(class_names, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(class_names, fontsize=8)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(f"{run_name.upper()} Confusion Matrix (Acc={acc:.4f}, Macro-F1={macro_f1:.4f})")
    for i in range(len(class_names)):
        for j in range(len(class_names)):
            val = cm[i, j]
            color = "white" if cm_norm[i, j] > 0.5 else "black"
            ax.text(j, i, str(val), ha="center", va="center", color=color, fontsize=7)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    plt.tight_layout()
    plt.savefig(config.PLOTS_DIR / f"{run_name}_confusion_matrix.png", dpi=160)
    plt.close(fig)

    summary = {
        "run_name": run_name,
        "model_name": ckpt["arch"].upper(),
        "input_mode": f"{len(band_indices)}-band" if len(band_indices) != 3 else "RGB-3band",
        "image_size": int(ckpt.get("image_size", config.IMAGE_SIZE)),
        "test_samples": int(len(labels_arr)),
        "params_count": int(count_parameters(model)),
        "epochs": int(train_meta["epochs"]) if train_meta else 0,
        "train_seconds": float(train_meta["train_seconds"]) if train_meta else 0.0,
        "test_accuracy": round(acc, 4),
        "macro_f1": round(macro_f1, 4),
        "weighted_f1": round(weighted_f1, 4),
        "ece": round(ece, 4),
        "mean_entropy": round(mean_entropy, 4),
        "mean_band_attention": mean_band_weights,
        "per_class_f1": {cls: round(float(report_dict[cls]["f1-score"]), 4) for cls in class_names},
    }
    (config.RESULTS_DIR / f"{run_name}_metrics.json").write_text(json.dumps(summary, indent=2))
    db.log_experiment(summary)
    print(
        f"[{run_name}] Test Accuracy={acc:.4f}, Macro-F1={macro_f1:.4f}, "
        f"Weighted-F1={weighted_f1:.4f}, ECE={ece:.4f}"
    )
    return summary


def build_model_comparison(summaries: List[Dict]) -> None:
    """Save comparative table and side-by-side bar chart across trained models."""
    df = pd.DataFrame(
        [
            {
                "run_name": s["run_name"],
                "model_name": s["model_name"],
                "input_mode": s["input_mode"],
                "params": s["params_count"],
                "train_seconds": s["train_seconds"],
                "test_accuracy": s["test_accuracy"],
                "macro_f1": s["macro_f1"],
                "weighted_f1": s["weighted_f1"],
                "ece": s["ece"],
            }
            for s in summaries
        ]
    )
    df.to_csv(config.RESULTS_DIR / "model_comparison.csv", index=False)

    if len(summaries) >= 2:
        fig, ax = plt.subplots(figsize=(8, 4))
        x = np.arange(len(df))
        width = 0.25
        ax.bar(x - width, df["test_accuracy"], width, label="Accuracy")
        ax.bar(x, df["macro_f1"], width, label="Macro-F1")
        ax.bar(x + width, df["weighted_f1"], width, label="Weighted-F1")
        ax.set_xticks(x)
        ax.set_xticklabels([f"{r.run_name}\n({r.input_mode})" for r in df.itertuples()])
        ax.set_ylim(0, 1.05)
        ax.set_ylabel("Score")
        ax.set_title("Model & Modality Comparison (Held-out EuroSAT-MS Test Set)")
        ax.legend()
        ax.grid(axis="y", alpha=0.3)
        plt.tight_layout()
        plt.savefig(config.PLOTS_DIR / "model_comparison.png", dpi=150)
        plt.close(fig)
