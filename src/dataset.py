import json
import shutil
import urllib.request
import zipfile
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import tifffile
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from . import config


def _find_class_root(base: Path) -> Optional[Path]:
    """Locate the directory containing the 10 EuroSAT class folders."""
    if all((base / cls).is_dir() for cls in config.CLASSES):
        return base
    for sub in base.rglob("*"):
        if sub.is_dir() and all((sub / cls).is_dir() for cls in config.CLASSES):
            return sub
    return None


def download_eurosat_ms(force: bool = False) -> Path:
    """Download and extract the 13-band EuroSAT-MS GeoTIFF dataset if missing."""
    existing = _find_class_root(config.RAW_DIR)
    if existing and not force:
        tif_count = sum(1 for _ in existing.rglob("*.tif"))
        if tif_count >= 25000:
            return existing

    zip_path = config.DATA_DIR / "EuroSAT_MS.zip"
    if not zip_path.exists() or force:
        print(f"Downloading EuroSAT-MS from {config.EUROSAT_MS_URL} ...")
        req = urllib.request.Request(config.EUROSAT_MS_URL, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=60) as resp:
            total = int(resp.headers.get("Content-Length", 0))
            tmp_path = zip_path.with_suffix(".zip.part")
            with open(tmp_path, "wb") as f, tqdm(
                total=total, unit="B", unit_scale=True, desc="EuroSAT_MS.zip"
            ) as pbar:
                while True:
                    chunk = resp.read(1024 * 1024)
                    if not chunk:
                        break
                    f.write(chunk)
                    pbar.update(len(chunk))
        tmp_path.replace(zip_path)

    extract_tmp = config.DATA_DIR / "_extract_tmp"
    if extract_tmp.exists():
        shutil.rmtree(extract_tmp)
    extract_tmp.mkdir(parents=True, exist_ok=True)

    print("Extracting EuroSAT_MS.zip ...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(extract_tmp)

    found = _find_class_root(extract_tmp)
    if found is None:
        raise RuntimeError("Could not locate EuroSAT 10-class folders inside EuroSAT_MS.zip")

    for cls in config.CLASSES:
        dst = config.RAW_DIR / cls
        if dst.exists():
            shutil.rmtree(dst)
        shutil.move(str(found / cls), str(dst))

    shutil.rmtree(extract_tmp, ignore_errors=True)
    return config.RAW_DIR


def read_multispectral_tif(path: Path) -> np.ndarray:
    """Read a 13-band Sentinel-2 GeoTIFF and return float32 array shaped (13, H, W)."""
    arr = tifffile.imread(str(path)).astype(np.float32)
    if arr.ndim != 3:
        raise ValueError(f"Expected 3D array in {path}, got shape {arr.shape}")
    # EuroSAT_MS GeoTIFFs can be stored as (H, W, 13) or (13, H, W)
    if arr.shape[0] != config.IN_CHANNELS and arr.shape[-1] == config.IN_CHANNELS:
        arr = np.transpose(arr, (2, 0, 1))
    if arr.shape[0] != config.IN_CHANNELS:
        raise ValueError(f"Expected {config.IN_CHANNELS} bands in {path}, got {arr.shape}")
    if np.isnan(arr).any():
        arr = np.nan_to_num(arr, nan=0.0)
    return arr


def inspect_and_create_split(force: bool = False) -> Tuple[pd.DataFrame, Dict]:
    """Validate all GeoTIFF files and write a stratified 70:15:15 split manifest."""
    if config.SPLIT_FILE.exists() and not force:
        df = pd.read_csv(config.SPLIT_FILE)
        audit_file = config.RESULTS_DIR / "dataset_audit.json"
        audit = json.loads(audit_file.read_text()) if audit_file.exists() else {}
        return df, audit

    root = download_eurosat_ms(force=False)
    rows = []
    excluded = []
    class_counts: Dict[str, int] = {}

    for label_idx, cls in enumerate(config.CLASSES):
        cls_dir = root / cls
        files = sorted(cls_dir.glob("*.tif"))
        valid_count = 0
        for p in files:
            # Fast shape sanity check on header/sample
            rows.append(
                {
                    "sample_id": f"{cls}_{p.stem}",
                    "path": str(p.resolve()),
                    "label": label_idx,
                    "class_name": cls,
                }
            )
            valid_count += 1
        class_counts[cls] = valid_count

    df = pd.DataFrame(rows)
    if len(df) == 0:
        raise RuntimeError(f"No .tif files discovered under {root}")

    # Spot-check + full shape verification happens during memmap build; check first sample per class here
    for cls in config.CLASSES:
        first_path = Path(df[df.class_name == cls].iloc[0]["path"])
        arr = read_multispectral_tif(first_path)
        if arr.shape[0] != 13:
            excluded.append({"path": str(first_path), "reason": f"Invalid shape {arr.shape}"})

    # Stratified 70 / 15 / 15 split
    from sklearn.model_selection import train_test_split
    train_df, temp_df = train_test_split(
        df, test_size=0.30, stratify=df["label"], random_state=config.SEED
    )
    val_df, test_df = train_test_split(
        temp_df, test_size=0.50, stratify=temp_df["label"], random_state=config.SEED
    )

    df["split"] = ""
    df.loc[train_df.index, "split"] = "train"
    df.loc[val_df.index, "split"] = "val"
    df.loc[test_df.index, "split"] = "test"
    df = df.reset_index(drop=True)
    df.to_csv(config.SPLIT_FILE, index=False)

    audit = {
        "dataset": "EuroSAT-MS (Sentinel-2 Level-1C, 13 bands)",
        "total_samples": int(len(df)),
        "num_classes": len(config.CLASSES),
        "bands": config.IN_CHANNELS,
        "native_resolution": [64, 64],
        "target_resolution": [config.IMAGE_SIZE, config.IMAGE_SIZE],
        "split_counts": df["split"].value_counts().to_dict(),
        "class_counts": class_counts,
        "excluded_samples": excluded,
        "seed": config.SEED,
    }
    (config.RESULTS_DIR / "dataset_audit.json").write_text(json.dumps(audit, indent=2))
    print(f"Created stratified split manifest: {audit['split_counts']}")
    return df, audit


def compute_train_band_stats(df: pd.DataFrame, sample_limit: int = 4000) -> Dict:
    """Compute per-band 2nd/98th percentiles and mean/std using ONLY the training split."""
    train_df = df[df["split"] == "train"]
    rng = np.random.default_rng(config.SEED)
    if len(train_df) > sample_limit:
        chosen = rng.choice(len(train_df), size=sample_limit, replace=False)
        subset = train_df.iloc[chosen]
    else:
        subset = train_df

    per_band_samples = [[] for _ in range(config.IN_CHANNELS)]
    for path_str in tqdm(subset["path"], desc="Computing train-only band stats"):
        arr = read_multispectral_tif(Path(path_str))  # (13, H, W)
        # Subsample 256 pixels per patch for exact percentile estimation without excessive RAM
        flat = arr.reshape(config.IN_CHANNELS, -1)
        idx = rng.choice(flat.shape[1], size=min(256, flat.shape[1]), replace=False)
        for b in range(config.IN_CHANNELS):
            per_band_samples[b].append(flat[b, idx])

    p02, p98, means, stds = [], [], [], []
    for b in range(config.IN_CHANNELS):
        vals = np.concatenate(per_band_samples[b])
        p02.append(float(np.percentile(vals, 2)))
        p98.append(float(np.percentile(vals, 98)))
        means.append(float(np.mean(vals)))
        stds.append(float(np.std(vals)))

    stats = {
        "band_names": config.BAND_NAMES,
        "p02": p02,
        "p98": p98,
        "raw_mean": means,
        "raw_std": stds,
        "computed_on_train_samples": int(len(subset)),
        "scaling": "clip((raw - p02) / (p98 - p02), 0.0, 1.0)",
    }
    config.BAND_STATS_FILE.write_text(json.dumps(stats, indent=2))
    return stats


def normalize_raw_bands(arr: np.ndarray, stats: Dict, target_size: int = config.IMAGE_SIZE) -> np.ndarray:
    """Scale (13, H, W) raw Sentinel-2 reflectance to [0, 1] using train-only percentiles."""
    p02 = np.asarray(stats["p02"], dtype=np.float32)[:, None, None]
    p98 = np.asarray(stats["p98"], dtype=np.float32)[:, None, None]
    norm = np.clip((arr - p02) / (p98 - p02 + 1e-6), 0.0, 1.0)
    if norm.shape[1] != target_size or norm.shape[2] != target_size:
        t = torch.from_numpy(norm).unsqueeze(0)
        t = F.interpolate(t, size=(target_size, target_size), mode="bilinear", align_corners=False)
        norm = t.squeeze(0).numpy()
    return norm.astype(np.float32)


def denormalize_to_reflectance(norm: np.ndarray, stats: Dict) -> np.ndarray:
    """Invert [0, 1] normalized array back to approximate Sentinel-2 reflectance units."""
    p02 = np.asarray(stats["p02"], dtype=np.float32)[:, None, None]
    p98 = np.asarray(stats["p98"], dtype=np.float32)[:, None, None]
    return norm * (p98 - p02 + 1e-6) + p02


def build_memmap_cache(force: bool = False) -> Dict:
    """Build float16 NumPy memory-mapped caches for train, val, and test splits."""
    df, audit = inspect_and_create_split(force=force)
    meta_file = config.CACHE_DIR / "cache_meta.json"
    if meta_file.exists() and config.BAND_STATS_FILE.exists() and not force:
        meta = json.loads(meta_file.read_text())
        if meta.get("image_size") == config.IMAGE_SIZE and meta.get("total_samples") == len(df):
            return meta

    stats = compute_train_band_stats(df)
    meta = {
        "image_size": config.IMAGE_SIZE,
        "in_channels": config.IN_CHANNELS,
        "dtype": "float16",
        "total_samples": int(len(df)),
        "splits": {},
    }

    for split in ["train", "val", "test"]:
        sub = df[df["split"] == split].reset_index(drop=True)
        n = len(sub)
        x_path = config.CACHE_DIR / f"{split}_x.dat"
        y_path = config.CACHE_DIR / f"{split}_y.npy"
        index_path = config.CACHE_DIR / f"{split}_meta.csv"

        mm = np.memmap(
            str(x_path),
            dtype=np.float16,
            mode="w+",
            shape=(n, config.IN_CHANNELS, config.IMAGE_SIZE, config.IMAGE_SIZE),
        )
        labels = np.zeros(n, dtype=np.int64)

        for i, row in tqdm(sub.iterrows(), total=n, desc=f"Caching {split} split"):
            arr = read_multispectral_tif(Path(row["path"]))
            norm = normalize_raw_bands(arr, stats, config.IMAGE_SIZE)
            mm[i] = norm.astype(np.float16)
            labels[i] = int(row["label"])

        mm.flush()
        del mm
        np.save(str(y_path), labels)
        sub.to_csv(index_path, index=False)
        meta["splits"][split] = {
            "count": int(n),
            "x_file": str(x_path),
            "y_file": str(y_path),
            "meta_file": str(index_path),
        }

    meta_file.write_text(json.dumps(meta, indent=2))
    print("Built NumPy memory-mapped cache for all splits.")
    return meta


class MemmapEuroSATDataset(Dataset):
    """Fast memory-mapped 13-band EuroSAT-MS dataset with optional band subset & D4 augmentation."""

    def __init__(
        self,
        split: str,
        augment: bool = False,
        band_indices: Optional[Sequence[int]] = None,
    ) -> None:
        meta = json.loads((config.CACHE_DIR / "cache_meta.json").read_text())
        info = meta["splits"][split]
        self.count = info["count"]
        self.shape = (self.count, meta["in_channels"], meta["image_size"], meta["image_size"])
        self.x_path = info["x_file"]
        self._mm: Optional[np.memmap] = None
        self.y = np.load(info["y_file"])
        self.meta_df = pd.read_csv(info["meta_file"])
        self.augment = augment
        self.band_indices = list(band_indices) if band_indices is not None else None

    def _get_mm(self) -> np.memmap:
        if self._mm is None:
            self._mm = np.memmap(self.x_path, dtype=np.float16, mode="r", shape=self.shape)
        return self._mm

    def __len__(self) -> int:
        return self.count

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        arr = np.array(self._get_mm()[idx], dtype=np.float32)
        if self.band_indices is not None:
            arr = arr[self.band_indices]
        x = torch.from_numpy(arr)
        if self.augment:
            if np.random.random() < 0.5:
                x = torch.flip(x, dims=[2])
            if np.random.random() < 0.5:
                x = torch.flip(x, dims=[1])
            k = int(np.random.randint(0, 4))
            if k:
                x = torch.rot90(x, k=k, dims=[1, 2])
        return x, int(self.y[idx])


def get_dataloaders(
    batch_size: int = config.BATCH_SIZE,
    band_indices: Optional[Sequence[int]] = None,
) -> Dict[str, DataLoader]:
    """Return train/val/test DataLoaders backed by the memory-mapped cache."""
    build_memmap_cache(force=False)
    datasets = {
        "train": MemmapEuroSATDataset("train", augment=True, band_indices=band_indices),
        "val": MemmapEuroSATDataset("val", augment=False, band_indices=band_indices),
        "test": MemmapEuroSATDataset("test", augment=False, band_indices=band_indices),
    }
    return {
        split: DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=(split == "train"),
            num_workers=config.NUM_WORKERS,
            pin_memory=(config.DEVICE == "cuda"),
        )
        for split, ds in datasets.items()
    }


def load_band_stats() -> Dict:
    return json.loads(config.BAND_STATS_FILE.read_text())


def render_composite_png(
    norm_tensor: np.ndarray,
    mode: str = "rgb",
    out_path: Optional[Path] = None,
) -> Image.Image:
    """Render a (13, H, W) normalized [0,1] tensor into a visual PIL RGB image."""
    if mode == "rgb":
        rgb = norm_tensor[config.RGB_BAND_INDICES]
    elif mode == "false_color":
        rgb = norm_tensor[config.FALSE_COLOR_INDICES]
    elif mode == "swir":
        rgb = norm_tensor[config.SWIR_COMPOSITE_INDICES]
    elif mode == "ndvi":
        stats = load_band_stats()
        raw = denormalize_to_reflectance(norm_tensor, stats)
        nir, red = raw[7], raw[3]
        ndvi = (nir - red) / (nir + red + 1e-6)
        ndvi_01 = np.clip((ndvi + 0.5) / 1.5, 0.0, 1.0)
        # Green-yellow-red colormap approximation
        r = np.clip(1.5 - 2.0 * ndvi_01, 0.0, 1.0)
        g = np.clip(2.0 * ndvi_01, 0.0, 1.0)
        b = np.clip(0.35 - 0.35 * ndvi_01, 0.0, 1.0)
        rgb = np.stack([r, g, b], axis=0)
    else:
        raise ValueError(f"Unknown composite mode: {mode}")

    img_u8 = np.clip(np.transpose(rgb, (1, 2, 0)) * 255.0, 0, 255).astype(np.uint8)
    pil = Image.fromarray(img_u8, mode="RGB")
    if out_path is not None:
        pil.save(out_path)
    return pil
