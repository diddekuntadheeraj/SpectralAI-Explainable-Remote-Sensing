import json
from typing import Dict, List

import networkx as nx
import numpy as np
import torch
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

from . import config
from .dataset import (
    MemmapEuroSATDataset,
    denormalize_to_reflectance,
    load_band_stats,
    render_composite_png,
)
from .models import load_checkpoint


def _auto_concept_tag(dominant_class: str, ndvi: float, ndwi: float, ndbi: float) -> str:
    """Assign an evidence-grounded label from measured spectral indices and dominant class."""
    if ndwi > 0.15:
        spectral_tag = "High-NDWI Water/Moisture"
    elif ndvi > 0.35:
        spectral_tag = "High-NDVI Dense Vegetation"
    elif ndvi > 0.15:
        spectral_tag = "Moderate-NDVI Vegetated Cover"
    elif ndbi > 0.0:
        spectral_tag = "Elevated-NDBI Built-up/Impervious"
    else:
        spectral_tag = "Mixed Soil/Surface Reflectance"
    return f"{spectral_tag} ({dominant_class})"


def build_concept_library(
    ckpt_name: str = "cnn_best.pt",
    n_clusters: int = 12,
    samples_per_class: int = 300,
) -> Dict:
    """
    Discover latent spectral-spatial concepts, compute spectral fingerprints,
    save representative prototypes, and construct the Concept Evidence Graph.
    """
    config.set_seed(config.SEED)
    model, ckpt = load_checkpoint(ckpt_name)
    run_name = ckpt.get("run_name", "cnn")
    train_ds = MemmapEuroSATDataset("train", augment=False)
    stats = load_band_stats()

    # Stratified subset of training set for deterministic, fast concept clustering
    chosen_indices: List[int] = []
    for cls_idx in range(config.NUM_CLASSES):
        pos = np.where(train_ds.y == cls_idx)[0][:samples_per_class]
        chosen_indices.extend(pos.tolist())

    sub_loader = torch.utils.data.DataLoader(
        torch.utils.data.Subset(train_ds, chosen_indices),
        batch_size=config.BATCH_SIZE,
        shuffle=False,
    )

    feats, labels = [], []
    with torch.no_grad():
        for x, y in sub_loader:
            z = model.forward_features(x.to(config.DEVICE)).cpu().numpy()
            feats.append(z)
            labels.extend(y.numpy().tolist())

    X = np.concatenate(feats, axis=0)
    y_arr = np.array(labels, dtype=np.int64)

    km = KMeans(n_clusters=n_clusters, random_state=config.SEED, n_init=10).fit(X)
    sil = float(silhouette_score(X, km.labels_))

    np.savez(
        config.RESULTS_DIR / f"{run_name}_concept_centers.npz",
        centers=km.cluster_centers_,
        features=X,
        clusters=km.labels_,
        labels=y_arr,
    )

    proto_dir = config.EXPLANATIONS_DIR / "concepts"
    proto_dir.mkdir(parents=True, exist_ok=True)

    concepts = []
    G = nx.Graph()
    for cls_name in config.CLASSES:
        G.add_node(f"class:{cls_name}", kind="class", label=cls_name)

    for cid in range(n_clusters):
        member_mask = (km.labels_ == cid)
        member_pos = np.where(member_mask)[0]
        dists = np.linalg.norm(X[member_mask] - km.cluster_centers_[cid], axis=1)
        order = np.argsort(dists)

        # Class composition inside cluster
        cls_counts = np.bincount(y_arr[member_mask], minlength=config.NUM_CLASSES)
        dom_idx = int(np.argmax(cls_counts))
        dom_cls = config.CLASSES[dom_idx]
        purity = float(cls_counts[dom_idx] / max(len(member_pos), 1))

        # Top 4 prototypes closest to centroid
        proto_items = []
        raw_spectra = []
        for rank in range(min(4, len(order))):
            ds_idx = chosen_indices[int(member_pos[order[rank]])]
            x_tile, y_tile = train_ds[ds_idx]
            x_np = x_tile.numpy()
            raw = denormalize_to_reflectance(x_np, stats)
            raw_spectra.append(raw.mean(axis=(1, 2)))

            rgb_path = proto_dir / f"{run_name}_c{cid}_p{rank}_rgb.png"
            fc_path = proto_dir / f"{run_name}_c{cid}_p{rank}_fc.png"
            render_composite_png(x_np, "rgb", rgb_path)
            render_composite_png(x_np, "false_color", fc_path)

            proto_items.append(
                {
                    "sample_id": str(train_ds.meta_df.iloc[ds_idx]["sample_id"]),
                    "true_class": config.CLASSES[int(y_tile)],
                    "distance": round(float(dists[order[rank]]), 4),
                    "rgb_image": f"/artifacts/explanations/concepts/{rgb_path.name}",
                    "fc_image": f"/artifacts/explanations/concepts/{fc_path.name}",
                }
            )

        mean_raw = np.mean(raw_spectra, axis=0)
        ndvi = float((mean_raw[7] - mean_raw[3]) / (mean_raw[7] + mean_raw[3] + 1e-6))
        ndwi = float((mean_raw[2] - mean_raw[7]) / (mean_raw[2] + mean_raw[7] + 1e-6))
        ndbi = float((mean_raw[11] - mean_raw[7]) / (mean_raw[11] + mean_raw[7] + 1e-6))
        tag = _auto_concept_tag(dom_cls, ndvi, ndwi, ndbi)

        class_dist = {
            config.CLASSES[i]: round(float(cls_counts[i] / max(len(member_pos), 1)), 4)
            for i in range(config.NUM_CLASSES)
            if cls_counts[i] > 0
        }

        concepts.append(
            {
                "concept_id": cid,
                "name": f"C{cid:02d}",
                "semantic_tag": tag,
                "size": int(len(member_pos)),
                "dominant_class": dom_cls,
                "purity": round(purity, 4),
                "mean_ndvi": round(ndvi, 4),
                "mean_ndwi": round(ndwi, 4),
                "mean_ndbi": round(ndbi, 4),
                "mean_spectrum": [round(float(v), 2) for v in mean_raw],
                "class_distribution": class_dist,
                "prototypes": proto_items,
            }
        )

        c_node = f"concept:C{cid:02d}"
        G.add_node(c_node, kind="concept", label=f"C{cid:02d}: {dom_cls}", purity=round(purity, 4))
        for cls_name, share in class_dist.items():
            if share >= 0.12:
                G.add_edge(c_node, f"class:{cls_name}", weight=round(share, 4), relation="class_assoc")

    # Concept-concept similarity edges
    centers = km.cluster_centers_
    norms = centers / (np.linalg.norm(centers, axis=1, keepdims=True) + 1e-8)
    sim_mat = norms @ norms.T
    for i in range(n_clusters):
        for j in range(i + 1, n_clusters):
            sim = float(sim_mat[i, j])
            if sim >= 0.65:
                G.add_edge(f"concept:C{i:02d}", f"concept:C{j:02d}", weight=round(sim, 4), relation="latent_sim")

    graph_data = {
        "nodes": [{"id": n, **G.nodes[n]} for n in G.nodes()],
        "edges": [{"source": u, "target": v, **d} for u, v, d in G.edges(data=True)],
    }

    library = {
        "run_name": run_name,
        "n_clusters": n_clusters,
        "silhouette_score": round(sil, 4),
        "sample_count": int(len(X)),
        "concepts": concepts,
    }
    (config.RESULTS_DIR / f"{run_name}_concept_library.json").write_text(json.dumps(library, indent=2))
    (config.RESULTS_DIR / f"{run_name}_concept_graph.json").write_text(json.dumps(graph_data, indent=2))
    print(f"[{run_name}] Discovered {n_clusters} concepts (silhouette={sil:.4f})")
    return library
