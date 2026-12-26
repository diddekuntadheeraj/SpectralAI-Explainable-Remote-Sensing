import html
import io
import json
from datetime import datetime, timezone
from typing import Dict

import pandas as pd

from . import config, db


def build_project_report(fmt: str = "html") -> tuple[bytes, str, str]:
    """Generate a downloadable full project evaluation report in html, md, json, or csv."""
    audit_file = config.RESULTS_DIR / "dataset_audit.json"
    audit = json.loads(audit_file.read_text()) if audit_file.exists() else {}
    comp_file = config.RESULTS_DIR / "model_comparison.csv"
    comp = pd.read_csv(comp_file).to_dict(orient="records") if comp_file.exists() else []
    cnn_bench = pd.read_csv(config.RESULTS_DIR / "cnn_xai_benchmark.csv").to_dict(orient="records") if (config.RESULTS_DIR / "cnn_xai_benchmark.csv").exists() else []
    vit_bench = pd.read_csv(config.RESULTS_DIR / "vit_xai_benchmark.csv").to_dict(orient="records") if (config.RESULTS_DIR / "vit_xai_benchmark.csv").exists() else []
    trace = db.fetch_table("traceability", limit=20)
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    bundle = {
        "title": "SpectralAI — Spectral-Spatial Explainable Remote Sensing Report",
        "generated_at": now,
        "dataset_audit": audit,
        "model_comparison": comp,
        "xai_benchmark": cnn_bench + vit_bench,
        "traceability": trace,
    }

    fmt = fmt.lower()
    if fmt == "json":
        return json.dumps(bundle, indent=2).encode("utf-8"), "application/json", "spectralai_project_report.json"

    if fmt == "csv":
        buf = io.StringIO()
        pd.DataFrame(comp).to_csv(buf, index=False)
        return buf.getvalue().encode("utf-8"), "text/csv", "spectralai_model_comparison.csv"

    if fmt == "md":
        lines = [
            "# SpectralAI — Spectral-Spatial Explainable Remote Sensing Report",
            f"Generated: {now}",
            "",
            "## 1. Dataset Summary",
            f"- Dataset: {audit.get('dataset', 'EuroSAT-MS')}",
            f"- Total Samples: {audit.get('total_samples', 'N/A')} | Classes: {audit.get('num_classes', 10)} | Bands: {audit.get('bands', 13)}",
            "",
            "## 2. Model Comparison (Held-out Test Split)",
            "| Run | Model | Input | Params | Accuracy | Macro-F1 | Weighted-F1 | ECE |",
            "|---|---|---|---:|---:|---:|---:|---:|",
        ]
        for r in comp:
            lines.append(
                f"| {r['run_name']} | {r['model_name']} | {r['input_mode']} | {r['params']} | "
                f"{r['test_accuracy']:.4f} | {r['macro_f1']:.4f} | {r['weighted_f1']:.4f} | {r['ece']:.4f} |"
            )
        lines += ["", "## 3. XAI Faithfulness & Stability", "| Model | Method | Insertion AUC | Deletion AUC | Cosine | Spearman |", "|---|---|---:|---:|---:|---:|"]
        for r in cnn_bench + vit_bench:
            lines.append(
                f"| {r['model_name']} | {r['method']} | {r['insertion_auc']:.4f} | {r['deletion_auc']:.4f} | "
                f"{r['stability_cosine']:.4f} | {r['stability_spearman']:.4f} |"
            )
        return "\n".join(lines).encode("utf-8"), "text/markdown", "spectralai_project_report.md"

    # Default: self-contained HTML report
    comp_rows = "".join(
        f"<tr><td>{html.escape(str(r['run_name']))}</td><td>{html.escape(str(r['model_name']))}</td>"
        f"<td>{html.escape(str(r['input_mode']))}</td><td>{r['params']:,}</td>"
        f"<td>{r['test_accuracy']*100:.2f}%</td><td>{r['macro_f1']*100:.2f}%</td>"
        f"<td>{r['weighted_f1']*100:.2f}%</td><td>{r['ece']:.4f}</td></tr>"
        for r in comp
    )
    xai_rows = "".join(
        f"<tr><td>{html.escape(str(r['model_name']))}</td><td>{html.escape(str(r['method']))}</td>"
        f"<td>{r['insertion_auc']:.4f}</td><td>{r['deletion_auc']:.4f}</td>"
        f"<td>{r['stability_cosine']:.4f}</td><td>{r['stability_spearman']:.4f}</td></tr>"
        for r in (cnn_bench + vit_bench)
    )
    doc = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>SpectralAI Project Report</title>
<style>body{{font-family:system-ui,sans-serif;max-width:960px;margin:28px auto;padding:0 16px;color:#142030;line-height:1.5}}
table{{width:100%;border-collapse:collapse;margin:12px 0}}th,td{{padding:8px;border:1px solid #d0dae6;text-align:left;font-size:13px}}
th{{background:#f0f5fa}}</style></head><body>
<h1>SpectralAI — Spectral-Spatial Explainable Remote Sensing Report</h1>
<p><strong>Generated:</strong> {html.escape(now)} | <strong>Dataset:</strong> {html.escape(str(audit.get('dataset', 'EuroSAT-MS')))} ({audit.get('total_samples', 27000)} patches, {audit.get('bands', 13)} bands)</p>
<h2>1. Model &amp; Modality Comparison</h2>
<table><tr><th>Run</th><th>Model</th><th>Input</th><th>Params</th><th>Test Accuracy</th><th>Macro-F1</th><th>Weighted-F1</th><th>ECE</th></tr>{comp_rows}</table>
<h2>2. XAI Faithfulness &amp; Perturbation Stability</h2>
<table><tr><th>Model</th><th>Method</th><th>Insertion AUC (↑)</th><th>Deletion AUC (↓)</th><th>Stability Cosine (↑)</th><th>Stability Spearman (↑)</th></tr>{xai_rows}</table>
</body></html>"""
    return doc.encode("utf-8"), "text/html", "spectralai_project_report.html"


def build_single_analysis_report(record: Dict, fmt: str = "html") -> tuple[bytes, str, str]:
    """Generate a downloadable report for a single live upload / test analysis."""
    payload = record["payload"]
    fmt = fmt.lower()
    if fmt == "json":
        return json.dumps(payload, indent=2).encode("utf-8"), "application/json", f"analysis_{record['id']}.json"

    boxes_html = "".join(
        f"<tr><td>#{b['id']}</td><td>{html.escape(b['label'])}</td><td>{b['confidence']*100:.1f}%</td>"
        f"<td>{b['bbox']}</td><td>{b['area_pct']}%</td><td>{html.escape(b['source'])}</td></tr>"
        for b in payload.get("detections", {}).get("boxes", [])
    ) or "<tr><td colspan='6'>No salient bounding boxes above area threshold.</td></tr>"

    seg_rows = "".join(
        f"<tr><td>{html.escape(item['class_name'])}</td><td>{item['area_pct']}%</td></tr>"
        for item in payload.get("segmentation", {}).get("legend", [])
    )

    doc = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>SpectralAI Analysis #{record['id']}</title>
<style>body{{font-family:system-ui,sans-serif;max-width:980px;margin:28px auto;padding:0 16px;color:#142030}}
.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:12px}}
.card{{border:1px solid #d5dfec;border-radius:8px;padding:10px;text-align:center}}
img{{width:100%;max-width:220px;border-radius:6px}}
table{{width:100%;border-collapse:collapse;margin:12px 0}}th,td{{padding:7px;border:1px solid #d5dfec;text-align:left;font-size:13px}}
th{{background:#f0f5fa}}</style></head><body>
<h1>SpectralAI Live Analysis Report (#{record['id']})</h1>
<p><strong>File:</strong> {html.escape(payload['filename'])} | <strong>Mode:</strong> {html.escape(payload['input_mode'])} ({payload['band_count']} bands) |
<strong>Predicted Land Cover:</strong> {html.escape(payload['predicted_class'])} ({payload['confidence']*100:.2f}%)</p>
<div class="grid">
  <div class="card"><img src="{payload['composites']['rgb']}" alt="RGB"><div>Input RGB</div></div>
  <div class="card"><img src="{payload['xai']['gradcam_b64']}" alt="Grad-CAM"><div>Grad-CAM XAI</div></div>
  <div class="card"><img src="{payload['xai']['ig_b64']}" alt="Integrated Gradients"><div>Integrated Gradients</div></div>
  <div class="card"><img src="{payload['segmentation']['overlay_b64']}" alt="Segmentation"><div>Segmentation Mask</div></div>
  <div class="card"><img src="{payload['detections']['overlay_b64']}" alt="Detections"><div>Object Bounding Boxes</div></div>
</div>
<h2>Available Spectral Bands ({payload['band_count']})</h2>
<p>{html.escape(', '.join(payload.get('available_bands', [])))}</p>
<h2>Detected Regions (Bounding Boxes)</h2>
<table><tr><th>ID</th><th>Label</th><th>Confidence</th><th>BBox [x,y,w,h]</th><th>Area %</th><th>Source</th></tr>{boxes_html}</table>
<h2>Semantic Segmentation Area Coverage</h2>
<table><tr><th>Class</th><th>Area %</th></tr>{seg_rows}</table>
</body></html>"""
    return doc.encode("utf-8"), "text/html", f"spectralai_analysis_{record['id']}.html"
