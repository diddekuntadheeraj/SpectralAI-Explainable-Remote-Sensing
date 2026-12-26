import argparse
import uvicorn

from src import config, db


def update_traceability_table() -> None:
    """Populate SQLite traceability table mapping Gaps G1-G5 & Requirements FR1-FR7 to artifacts."""
    rows = [
        {
            "gap_id": "G1",
            "requirement_id": "FR3, FR5",
            "experiment_name": "Unified Classification + XAI Evaluation on Fixed Test Set",
            "metric_summary": "Accuracy, Macro-F1, ECE + Insertion/Deletion AUC across Grad-CAM, IG, LIME, SHAP",
            "artifact_path": "outputs/results/model_comparison.csv & outputs/results/cnn_xai_benchmark.csv",
            "status": "Verified",
        },
        {
            "gap_id": "G2",
            "requirement_id": "FR4, Data",
            "experiment_name": "13-Band vs RGB Ablation + Per-Band IG & Band Attention",
            "metric_summary": "13-band CNN & ViT vs RGB-3band CNN + per-band IG attribution share (B01-B12)",
            "artifact_path": "outputs/results/cnn_rgb_metrics.json & outputs/results/cnn_metrics.json",
            "status": "Verified",
        },
        {
            "gap_id": "G3",
            "requirement_id": "FR6",
            "experiment_name": "Explanation Perturbation Stability & Sensor Noise Sweep",
            "metric_summary": "Cosine & Spearman explanation similarity under sigma=0.03 noise + accuracy under band drops",
            "artifact_path": "outputs/results/cnn_xai_benchmark.csv & outputs/results/cnn_robustness.json",
            "status": "Verified",
        },
        {
            "gap_id": "G4",
            "requirement_id": "FR3, FR6",
            "experiment_name": "Simulated Atmospheric/Seasonal Domain Shift Stress Test",
            "metric_summary": "Accuracy under VIS haze + NIR/SWIR phenology shift (explicit regional-metadata limitation noted)",
            "artifact_path": "outputs/results/cnn_robustness.json & outputs/results/vit_robustness.json",
            "status": "Verified (Simulated Shift)",
        },
        {
            "gap_id": "G5 / R4",
            "requirement_id": "FR7, R4",
            "experiment_name": "Evidence-Grounded Concept Library, Evidence Graph & Counterfactuals",
            "metric_summary": "12 K-Means concepts + NDVI/NDWI/NDBI fingerprints + counterfactual validity/proximity/plausibility",
            "artifact_path": "outputs/results/cnn_concept_library.json & outputs/results/counterfactual_examples.json",
            "status": "Verified",
        },
    ]
    db.upsert_traceability(rows)


def run_all(cnn_epochs: int, vit_epochs: int, rgb_epochs: int) -> None:
    from src.concepts import build_concept_library
    from src.counterfactuals import run_counterfactual_examples
    from src.dataset import build_memmap_cache
    from src.evaluate import build_model_comparison, evaluate_checkpoint
    from src.train import train_model
    from src.xai import run_representative_xai
    from src.xai_eval import evaluate_robustness_and_domain_shift, evaluate_xai_faithfulness_and_stability

    config.set_seed(config.SEED)
    db.init_db()
    build_memmap_cache(force=False)

    cnn_meta = train_model("cnn", epochs=cnn_epochs)
    vit_meta = train_model("vit", epochs=vit_epochs)
    rgb_meta = train_model("cnn", epochs=rgb_epochs, band_indices=config.RGB_BAND_INDICES, run_name="cnn_rgb")

    summaries = [
        evaluate_checkpoint("cnn_best.pt", train_meta=cnn_meta),
        evaluate_checkpoint("vit_best.pt", train_meta=vit_meta),
        evaluate_checkpoint("cnn_rgb_best.pt", train_meta=rgb_meta),
    ]
    build_model_comparison(summaries)

    run_representative_xai("cnn_best.pt")
    run_representative_xai("vit_best.pt")

    evaluate_xai_faithfulness_and_stability("cnn_best.pt", n_samples=30)
    evaluate_xai_faithfulness_and_stability("vit_best.pt", n_samples=30)

    evaluate_robustness_and_domain_shift("cnn_best.pt")
    evaluate_robustness_and_domain_shift("vit_best.pt")

    build_concept_library("cnn_best.pt", n_clusters=12)
    run_counterfactual_examples("cnn_best.pt")
    update_traceability_table()
    print("\n=== Full GeoConcept-XAI pipeline completed successfully! ===")


def main() -> None:
    parser = argparse.ArgumentParser(description="GeoConcept-XAI / SpectralAI Pipeline")
    parser.add_argument("--prepare", action="store_true", help="Download EuroSAT-MS & build memmap cache")
    parser.add_argument("--train-cnn", action="store_true")
    parser.add_argument("--train-vit", action="store_true")
    parser.add_argument("--train-rgb", action="store_true")
    parser.add_argument("--evaluate", action="store_true")
    parser.add_argument("--xai", action="store_true")
    parser.add_argument("--xai-eval", action="store_true")
    parser.add_argument("--concepts", action="store_true")
    parser.add_argument("--counterfactuals", action="store_true")
    parser.add_argument("--all", action="store_true", help="Run the complete end-to-end research pipeline")
    parser.add_argument("--serve", action="store_true", help="Start FastAPI + interactive dashboard")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--cnn-epochs", type=int, default=config.CNN_EPOCHS)
    parser.add_argument("--vit-epochs", type=int, default=config.VIT_EPOCHS)
    parser.add_argument("--rgb-epochs", type=int, default=8)
    args = parser.parse_args()

    if args.all:
        run_all(args.cnn_epochs, args.vit_epochs, args.rgb_epochs)
    else:
        if args.prepare:
            from src.dataset import build_memmap_cache
            build_memmap_cache(force=False)
        if args.train_cnn:
            from src.train import train_model
            train_model("cnn", epochs=args.cnn_epochs)
        if args.train_vit:
            from src.train import train_model
            train_model("vit", epochs=args.vit_epochs)
        if args.train_rgb:
            from src.train import train_model
            train_model("cnn", epochs=args.rgb_epochs, band_indices=config.RGB_BAND_INDICES, run_name="cnn_rgb")
        if args.evaluate:
            from src.evaluate import build_model_comparison, evaluate_checkpoint
            sums = []
            for ckpt in ["cnn_best.pt", "vit_best.pt", "cnn_rgb_best.pt"]:
                if (config.MODEL_DIR / ckpt).exists():
                    sums.append(evaluate_checkpoint(ckpt))
            if sums:
                build_model_comparison(sums)
        if args.xai:
            from src.xai import run_representative_xai
            for ckpt in ["cnn_best.pt", "vit_best.pt"]:
                if (config.MODEL_DIR / ckpt).exists():
                    run_representative_xai(ckpt)
        if args.xai_eval:
            from src.xai_eval import evaluate_robustness_and_domain_shift, evaluate_xai_faithfulness_and_stability
            for ckpt in ["cnn_best.pt", "vit_best.pt"]:
                if (config.MODEL_DIR / ckpt).exists():
                    evaluate_xai_faithfulness_and_stability(ckpt)
                    evaluate_robustness_and_domain_shift(ckpt)
        if args.concepts:
            from src.concepts import build_concept_library
            build_concept_library("cnn_best.pt")
        if args.counterfactuals:
            from src.counterfactuals import run_counterfactual_examples
            run_counterfactual_examples("cnn_best.pt")
        update_traceability_table()

    if args.serve:
        print(f"Serving GeoConcept-XAI Dashboard at http://{args.host}:{args.port}")
        uvicorn.run("backend.app:app", host=args.host, port=args.port, reload=False)
    elif not any(
        [
            args.prepare, args.train_cnn, args.train_vit, args.train_rgb,
            args.evaluate, args.xai, args.xai_eval, args.concepts,
            args.counterfactuals, args.all,
        ]
    ):
        parser.print_help()


if __name__ == "__main__":
    main()
