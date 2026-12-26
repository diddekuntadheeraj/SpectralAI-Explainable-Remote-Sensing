import json
import time
from typing import Optional, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import torch
import torch.nn as nn
from tqdm import tqdm

from . import config
from .dataset import get_dataloaders
from .models import build_model, count_parameters


def train_model(
    arch: str = "cnn",
    epochs: Optional[int] = None,
    band_indices: Optional[Sequence[int]] = None,
    run_name: Optional[str] = None,
) -> dict:
    """Train a 13-band (or RGB ablation) Spectral-Spatial CNN or ViT on EuroSAT-MS."""
    config.set_seed(config.SEED)
    in_channels = len(band_indices) if band_indices is not None else config.IN_CHANNELS
    input_mode = f"{in_channels}-band" if in_channels != 3 else "RGB-3band"
    run_name = run_name or (f"{arch}_rgb" if in_channels == 3 else arch)
    if epochs is None:
        epochs = config.CNN_EPOCHS if arch == "cnn" else config.VIT_EPOCHS

    loaders = get_dataloaders(batch_size=config.BATCH_SIZE, band_indices=band_indices)
    model = build_model(arch, in_channels=in_channels, num_classes=config.NUM_CLASSES).to(config.DEVICE)
    params_count = count_parameters(model)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.LEARNING_RATE, weight_decay=config.WEIGHT_DECAY
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)

    best_val_acc = -1.0
    best_val_loss = float("inf")
    history = []
    ckpt_path = config.MODEL_DIR / f"{run_name}_best.pt"

    print(f"\n=== Training {run_name} ({arch.upper()}, {input_mode}, params={params_count:,}, device={config.DEVICE}) ===")
    t0 = time.perf_counter()

    for epoch in range(1, epochs + 1):
        model.train()
        tr_loss, tr_correct, tr_total = 0.0, 0, 0
        for x, y in tqdm(loaders["train"], desc=f"[{run_name}] Epoch {epoch}/{epochs}", leave=False):
            x, y = x.to(config.DEVICE), y.to(config.DEVICE)
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()
            tr_loss += loss.item() * y.size(0)
            tr_correct += (logits.argmax(dim=1) == y).sum().item()
            tr_total += y.size(0)

        scheduler.step()
        train_loss = tr_loss / max(tr_total, 1)
        train_acc = tr_correct / max(tr_total, 1)

        model.eval()
        va_loss, va_correct, va_total = 0.0, 0, 0
        with torch.no_grad():
            for x, y in loaders["val"]:
                x, y = x.to(config.DEVICE), y.to(config.DEVICE)
                logits = model(x)
                va_loss += criterion(logits, y).item() * y.size(0)
                va_correct += (logits.argmax(dim=1) == y).sum().item()
                va_total += y.size(0)

        val_loss = va_loss / max(va_total, 1)
        val_acc = va_correct / max(va_total, 1)
        history.append(
            {
                "epoch": epoch,
                "train_loss": round(train_loss, 5),
                "train_acc": round(train_acc, 5),
                "val_loss": round(val_loss, 5),
                "val_acc": round(val_acc, 5),
                "lr": round(scheduler.get_last_lr()[0], 7),
            }
        )
        print(
            f"[{run_name}] Epoch {epoch:02d}/{epochs} | "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} | "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.4f}"
        )

        if val_acc > best_val_acc or (val_acc == best_val_acc and val_loss < best_val_loss):
            best_val_acc = val_acc
            best_val_loss = val_loss
            torch.save(
                {
                    "arch": arch,
                    "run_name": run_name,
                    "in_channels": in_channels,
                    "band_indices": list(band_indices) if band_indices is not None else list(range(config.IN_CHANNELS)),
                    "class_names": config.CLASSES,
                    "image_size": config.IMAGE_SIZE,
                    "best_val_acc": best_val_acc,
                    "model": model.state_dict(),
                },
                ckpt_path,
            )

    train_seconds = time.perf_counter() - t0
    hist_df = pd.DataFrame(history)
    hist_csv = config.RESULTS_DIR / f"{run_name}_history.csv"
    hist_df.to_csv(hist_csv, index=False)

    # Save training curves
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(hist_df["epoch"], hist_df["train_loss"], label="Train Loss")
    axes[0].plot(hist_df["epoch"], hist_df["val_loss"], label="Val Loss")
    axes[0].set_title(f"{run_name.upper()} Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(hist_df["epoch"], hist_df["train_acc"], label="Train Acc")
    axes[1].plot(hist_df["epoch"], hist_df["val_acc"], label="Val Acc")
    axes[1].set_title(f"{run_name.upper()} Accuracy (Best Val={best_val_acc:.4f})")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(config.PLOTS_DIR / f"{run_name}_training.png", dpi=150)
    plt.close(fig)

    result_meta = {
        "run_name": run_name,
        "arch": arch,
        "input_mode": input_mode,
        "epochs": epochs,
        "params_count": params_count,
        "train_seconds": round(train_seconds, 2),
        "best_val_acc": round(best_val_acc, 4),
        "checkpoint": str(ckpt_path),
    }
    (config.RESULTS_DIR / f"{run_name}_train_meta.json").write_text(json.dumps(result_meta, indent=2))
    return result_meta
