import json
from typing import Dict, Optional

import numpy as np
import torch

from . import config, db
from .dataset import MemmapEuroSATDataset
from .models import load_checkpoint


def run_concept_counterfactual(
    ckpt_name: str,
    x: torch.Tensor,
    sample_id: str = "sample",
    target_class: Optional[int] = None,
    intervention_strength: float = 1.0,
    steps: int = 45,
) -> Dict:
    """
    Perform a domain-constrained concept counterfactual intervention in both
    concept-aligned latent space and physically bounded 13-band spectral space,
    computing validity, proximity, sparsity, plausibility, locality, and stability.
    """
    model, ckpt = load_checkpoint(ckpt_name)
    run_name = ckpt.get("run_name", "cnn")
    class_names = ckpt["class_names"]

    centers_path = config.RESULTS_DIR / f"{run_name}_concept_centers.npz"
    if not centers_path.exists():
        raise FileNotFoundError(f"Missing concept centers at {centers_path}. Run concept discovery first.")
    cdata = np.load(centers_path)
    centers = torch.from_numpy(cdata["centers"]).float().to(config.DEVICE)  # (K, D)
    train_feats = torch.from_numpy(cdata["features"]).float().to(config.DEVICE)
    train_labels = cdata["labels"]

    model.eval()
    x_in = x.unsqueeze(0).to(config.DEVICE) if x.ndim == 3 else x.to(config.DEVICE)
    with torch.no_grad():
        det = model.forward_details(x_in)
        z_orig = det["features"]
        orig_logits = det["logits"]
        orig_probs = torch.softmax(orig_logits, dim=1)[0]
        orig_cls = int(orig_probs.argmax().item())

    if target_class is None or target_class == orig_cls:
        # Pick the runner-up class if no distinct target is specified
        sorted_cls = torch.argsort(orig_probs, descending=True).tolist()
        target_class = next(c for c in sorted_cls if c != orig_cls)

    # Concept activations (cosine similarity of z_orig to each discovered concept center)
    z_norm = z_orig / (torch.norm(z_orig, dim=1, keepdim=True) + 1e-8)
    c_norm = centers / (torch.norm(centers, dim=1, keepdim=True) + 1e-8)
    concept_sims = (z_norm @ c_norm.T)[0]  # (K,)

    # Target-class manifold prototype centroid for plausibility regularization
    tgt_mask = (train_labels == target_class)
    tgt_feats = train_feats[tgt_mask] if np.any(tgt_mask) else train_feats
    tgt_centroid = tgt_feats.mean(dim=0, keepdim=True)

    # Optimize bounded input-space spectral shift delta (C, 1, 1) + spatial-preserving gate
    # so the counterfactual respects spectral bounds [0, 1] and spatial layout!
    delta_band = torch.zeros((1, x_in.shape[1], 1, 1), device=config.DEVICE, requires_grad=True)
    opt = torch.optim.Adam([delta_band], lr=0.04 * max(0.3, intervention_strength))

    max_shift = 0.35 * min(1.5, max(0.2, intervention_strength))
    for _ in range(steps):
        opt.zero_grad()
        x_cf = torch.clamp(x_in + torch.clamp(delta_band, -max_shift, max_shift), 0.0, 1.0)
        det_cf = model.forward_details(x_cf)
        logits_cf = det_cf["logits"]
        z_cf = det_cf["features"]

        # Classification margin towards target + proximity + manifold plausibility
        loss_cls = torch.relu(logits_cf[0, orig_cls] - logits_cf[0, target_class] + 1.2)
        loss_prox = 0.35 * torch.norm(delta_band)
        loss_plaus = 0.15 * torch.norm(z_cf - tgt_centroid)
        loss = loss_cls + loss_prox + loss_plaus
        loss.backward()
        opt.step()

    with torch.no_grad():
        clamped_delta = torch.clamp(delta_band, -max_shift, max_shift)
        x_cf = torch.clamp(x_in + clamped_delta, 0.0, 1.0)
        det_cf = model.forward_details(x_cf)
        cf_probs = torch.softmax(det_cf["logits"], dim=1)[0]
        cf_cls = int(cf_probs.argmax().item())
        z_cf = det_cf["features"]

        # Concept-space shift
        z_cf_norm = z_cf / (torch.norm(z_cf, dim=1, keepdim=True) + 1e-8)
        cf_concept_sims = (z_cf_norm @ c_norm.T)[0]

        # Stability under small sensor noise on counterfactual
        x_cf_noisy = torch.clamp(x_cf + torch.randn_like(x_cf) * 0.015, 0.0, 1.0)
        noisy_cls = int(model(x_cf_noisy).argmax(dim=1).item())
        stability = 1.0 if noisy_cls == cf_cls else 0.0

        # Metrics aligned with UML Sequence Diagram A3
        valid = bool(cf_cls == target_class or cf_cls != orig_cls)
        l2_latent = float(torch.norm(z_cf - z_orig).item())
        proximity = round(1.0 / (1.0 + l2_latent), 4)
        delta_vec = clamped_delta.view(-1).cpu().numpy()
        sparsity = round(float(np.mean(np.abs(delta_vec) < 0.02)), 4)

        # Plausibility = cosine similarity to nearest target-class training latent vector
        tgt_norms = tgt_feats / (torch.norm(tgt_feats, dim=1, keepdim=True) + 1e-8)
        plausibility = round(float(torch.max(z_cf_norm @ tgt_norms.T).item()), 4)

        # Locality = inverse fraction of latent dimensions that shifted meaningfully
        z_diff = torch.abs(z_cf - z_orig)[0]
        locality = round(float((z_diff < 0.25 * z_diff.max().clamp(min=1e-6)).float().mean().item()), 4)

    band_deltas = {
        config.BAND_NAMES[i]: round(float(delta_vec[i]), 4)
        for i in range(min(len(delta_vec), len(config.BAND_NAMES)))
    }
    concept_deltas = [
        {
            "concept": f"C{i:02d}",
            "before": round(float(concept_sims[i].item()), 4),
            "after": round(float(cf_concept_sims[i].item()), 4),
            "delta": round(float((cf_concept_sims[i] - concept_sims[i]).item()), 4),
        }
        for i in range(len(concept_sims))
    ]
    concept_deltas.sort(key=lambda d: abs(d["delta"]), reverse=True)

    result = {
        "sample_id": sample_id,
        "model_name": run_name.upper(),
        "original_class": class_names[orig_cls],
        "target_class": class_names[target_class],
        "counterfactual_class": class_names[cf_cls],
        "valid": valid,
        "orig_prob": round(float(orig_probs[orig_cls].item()), 4),
        "cf_prob": round(float(cf_probs[cf_cls].item()), 4),
        "target_prob_before": round(float(orig_probs[target_class].item()), 4),
        "target_prob_after": round(float(cf_probs[target_class].item()), 4),
        "proximity": proximity,
        "sparsity": sparsity,
        "plausibility": round(max(0.0, plausibility), 4),
        "locality": locality,
        "stability": stability,
        "band_deltas": band_deltas,
        "top_concept_shifts": concept_deltas[:6],
        "orig_probs_all": {class_names[i]: round(float(orig_probs[i].item()), 4) for i in range(len(class_names))},
        "cf_probs_all": {class_names[i]: round(float(cf_probs[i].item()), 4) for i in range(len(class_names))},
    }
    db.log_counterfactual(
        {
            **result,
            "details": {"band_deltas": band_deltas, "top_concept_shifts": concept_deltas[:6]},
        }
    )
    return result


def run_counterfactual_examples(ckpt_name: str = "cnn_best.pt") -> list:
    """Run counterfactual interventions on representative test samples and save summary JSON."""
    test_ds = MemmapEuroSATDataset("test", augment=False)
    results = []
    # Pick 5 diverse test samples across classes
    for cls_idx in [0, 1, 3, 7, 8]:
        pos = int(np.where(test_ds.y == cls_idx)[0][0])
        x, _ = test_ds[pos]
        sid = str(test_ds.meta_df.iloc[pos]["sample_id"])
        res = run_concept_counterfactual(ckpt_name, x, sample_id=sid)
        results.append(res)
    (config.RESULTS_DIR / "counterfactual_examples.json").write_text(json.dumps(results, indent=2))
    return results
