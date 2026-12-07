"""Explainability improvements — PathoTrust v3, improvement #6.

Methods are implemented against the SAME model-agnostic interface as v2
``space-build/medtrust/explain.py`` — ``predict_fn(batch (N,H,W,3) uint8)
-> probs (N,K)`` — plus gradient-based methods against a torch-model
interface (float tensor (N,3,H,W) in [0,1] -> logits).

Histology status: BLOCKED. No raw histology images are reachable (only
Phikon2 embeddings + manifest locally; Drive holds the raw dataset only as
split archive parts, ~15 GB). Every number produced by the runner in this
package is SYNTHETIC / MOCK unless explicitly labelled otherwise. See
``PROTOCOL.md`` and ``run_histology_protocol.py`` for the unblocking
requirements and the ready-to-run protocol.
"""
from explainability.methods import (
    gradcam,
    gradcam_applicability,
    integrated_gradients,
    patch_attribution,
    vit_attention_attribution,
)
from explainability.evaluation import (
    deletion_insertion,
    diagnose_saturation,
    faithfulness_score,
    heatmap_pearson,
    random_baseline_auc,
    topk_overlap,
)

__all__ = [
    "integrated_gradients",
    "gradcam",
    "gradcam_applicability",
    "patch_attribution",
    "vit_attention_attribution",
    "deletion_insertion",
    "random_baseline_auc",
    "faithfulness_score",
    "heatmap_pearson",
    "topk_overlap",
    "diagnose_saturation",
]
