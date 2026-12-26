import os
from pathlib import Path
import random
from dotenv import load_dotenv
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")

SPECTRALAI_API_KEY = os.getenv("SPECTRALAI_API_KEY", "spectralai-dev-key-2026")
ADMIN_USER = os.getenv("SPECTRALAI_ADMIN_USER", "researcher")
ADMIN_PASS = os.getenv("SPECTRALAI_ADMIN_PASS", "spectral2026")
AUTH_SECRET = os.getenv("SPECTRALAI_SECRET", "spectralai-local-session-secret-2026")
SENTINEL_HUB_CLIENT_ID = os.getenv("SENTINEL_HUB_CLIENT_ID", "")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
CACHE_DIR = DATA_DIR / "cache"
SPLIT_FILE = DATA_DIR / "split_manifest.csv"
BAND_STATS_FILE = CACHE_DIR / "band_stats.json"

MODEL_DIR = ROOT / "models"
OUTPUT_DIR = ROOT / "outputs"
PLOTS_DIR = OUTPUT_DIR / "plots"
EXPLANATIONS_DIR = OUTPUT_DIR / "explanations"
RESULTS_DIR = OUTPUT_DIR / "results"
UPLOADS_DIR = OUTPUT_DIR / "uploads"
DB_PATH = OUTPUT_DIR / "experiments.db"
MPL_DIR = OUTPUT_DIR / ".mplconfig"

for _folder in [
    DATA_DIR, RAW_DIR, CACHE_DIR, MODEL_DIR,
    OUTPUT_DIR, PLOTS_DIR, EXPLANATIONS_DIR, RESULTS_DIR, UPLOADS_DIR, MPL_DIR,
]:
    _folder.mkdir(parents=True, exist_ok=True)

os.environ.setdefault("MPLCONFIGDIR", str(MPL_DIR))

SEED = 42
IMAGE_SIZE = 64  # Native Sentinel-2 EuroSAT-MS resolution (64x64, 13 bands)
IN_CHANNELS = 13
NUM_CLASSES = 10

EUROSAT_MS_URL = "https://zenodo.org/records/7711810/files/EuroSAT_MS.zip"

CLASSES = [
    "AnnualCrop",
    "Forest",
    "HerbaceousVegetation",
    "Highway",
    "Industrial",
    "Pasture",
    "PermanentCrop",
    "Residential",
    "River",
    "SeaLake",
]

# Official Sentinel-2 MSI 13-band ordering used in EuroSAT_MS
BAND_NAMES = [
    "B01", "B02", "B03", "B04", "B05", "B06", "B07",
    "B08", "B8A", "B09", "B10", "B11", "B12",
]

BAND_INFO = [
    {"index": 0, "name": "B01", "label": "Coastal Aerosol", "wavelength_nm": 443, "group": "VIS"},
    {"index": 1, "name": "B02", "label": "Blue", "wavelength_nm": 490, "group": "VIS"},
    {"index": 2, "name": "B03", "label": "Green", "wavelength_nm": 560, "group": "VIS"},
    {"index": 3, "name": "B04", "label": "Red", "wavelength_nm": 665, "group": "VIS"},
    {"index": 4, "name": "B05", "label": "Red Edge 1", "wavelength_nm": 705, "group": "RedEdge"},
    {"index": 5, "name": "B06", "label": "Red Edge 2", "wavelength_nm": 740, "group": "RedEdge"},
    {"index": 6, "name": "B07", "label": "Red Edge 3", "wavelength_nm": 783, "group": "RedEdge"},
    {"index": 7, "name": "B08", "label": "NIR", "wavelength_nm": 842, "group": "NIR"},
    {"index": 8, "name": "B8A", "label": "Narrow NIR", "wavelength_nm": 865, "group": "NIR"},
    {"index": 9, "name": "B09", "label": "Water Vapour", "wavelength_nm": 945, "group": "SWIR/Atm"},
    {"index": 10, "name": "B10", "label": "SWIR Cirrus", "wavelength_nm": 1375, "group": "SWIR/Atm"},
    {"index": 11, "name": "B11", "label": "SWIR 1", "wavelength_nm": 1610, "group": "SWIR"},
    {"index": 12, "name": "B12", "label": "SWIR 2", "wavelength_nm": 2190, "group": "SWIR"},
]

RGB_BAND_INDICES = [3, 2, 1]       # B04 (Red), B03 (Green), B02 (Blue)
FALSE_COLOR_INDICES = [7, 3, 2]    # B08 (NIR), B04 (Red), B03 (Green)
SWIR_COMPOSITE_INDICES = [12, 8, 3]  # B12, B8A, B04

BATCH_SIZE = 128
NUM_WORKERS = 0
CNN_EPOCHS = 8
VIT_EPOCHS = 10
LEARNING_RATE = 2e-3
WEIGHT_DECAY = 1e-4
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def set_seed(seed: int = SEED) -> None:
    """Fix random seeds across Python, NumPy, and PyTorch for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
