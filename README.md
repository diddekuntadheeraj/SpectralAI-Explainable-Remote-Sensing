# SpectralAI — Spectral-Spatial Explainable Remote Sensing

Complete end-to-end remote sensing AI platform built with **React.js, Python FastAPI, PyTorch, OpenCV, Captum, and EuroSAT-MS (13-band Sentinel-2)**.

## Key Capabilities
- **13-Band Sentinel-2 + RGB Live Upload Analysis (`src/vision_analysis.py`)**: Upload `.tif`/`.tiff` (13-band or 3-band), `.npy`, or `.png`/`.jpg` images from the dashboard or external applications (`POST /api/v1/analyze` with `X-API-Key`).
- **Land-Cover Classification (`src/models.py`)**:
  - `SpectralSpatialCNN` (13-band): **97.56% test accuracy** (`cnn_best.pt`)
  - `LightweightSpectralViT` (13-band): **96.59% test accuracy** (`vit_best.pt`)
  - `SpectralSpatialCNN` (RGB 3-band ablation): **93.38% test accuracy** (`cnn_rgb_best.pt`)
- **OpenCV Segmentation & Object Bounding Boxes**: Sliding-window PyTorch patch inference + OpenCV smoothing & contour detection producing pixel-level segmentation masks, area coverage %, and region bounding boxes.
- **Explainable AI & Faithfulness Evaluation (`src/xai.py`, `src/xai_eval.py`)**: Grad-CAM, Integrated Gradients (spatial + 13-band attribution), 13-band LIME, GradientSHAP, Insertion/Deletion AUC, perturbation stability, noise/band-drop tests, 12 discovered K-Means concepts (`src/concepts.py`), and domain-constrained counterfactuals (`src/counterfactuals.py`).
- **Authentication, API Keys & Reports (`src/auth.py`, `src/reports.py`, `src/db.py`)**: Signed Bearer login (`researcher` / `spectral2026`), `.env` `SPECTRALAI_API_KEY` for external apps, SQLite analysis history, and downloadable HTML/Markdown/CSV/JSON reports.

## Run in VS Code
1. Open `c:\Users\didde\Downloads\major project` in VS Code.
2. Select `.venv\Scripts\python.exe` (auto-configured in `.vscode/settings.json`).
3. Configure `.env` (already initialized from `.env.example`).
4. Press `F5` (`SpectralAI: Start FastAPI + React Dashboard`) or run in VS Code terminal:
   ```powershell
   .\.venv\Scripts\python.exe main.py --serve --host 127.0.0.1 --port 8000
   ```
5. Open `http://127.0.0.1:8000` and sign in with `researcher` / `spectral2026`.
