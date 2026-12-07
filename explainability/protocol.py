"""Histology comparison protocol — PathoTrust v3, improvement #6.

Two parts:

1. ``check_histology_prerequisites`` — the BLOCKED gate. It inspects the
   workspace for (a) extracted raw tiles and (b) a runnable Phikon-v2
   backbone, and returns a status dict. As of 2026-12-07 both are missing,
   so any histology run must stop here rather than fabricate numbers.
2. ``select_samples`` — sample selection for the comparison, runnable NOW
   because it needs only the stored reproduction logits
   (``trust_engine_v3/results/logits.npz``) and the manifest, not images.
   It stratifies by split, correctness, confidence band, and class, so
   the image IDs are ready the moment tiles become available.

Classes (9): ADI BACK DEB LYM MUC MUS NORM STR TUM.
"""
import json
import os
from pathlib import Path

import numpy as np

CLASSES = ["ADI", "BACK", "DEB", "LYM", "MUC", "MUS", "NORM", "STR", "TUM"]

WORKSPACE = Path(__file__).resolve().parents[2]  # ~/workspace
V3 = WORKSPACE / "medtrust-v3"
LOGITS = V3 / "trust_engine_v3" / "results" / "logits.npz"
MANIFEST = V3 / "data" / "manifest.csv"


def check_histology_prerequisites(images_dir=None, backbone=None):
    """Check whether the real histology comparison can run.

    ``images_dir``: directory of extracted 224x224 tiles (default:
    ``medtrust-v3/data/raw``). ``backbone``: path to a Phikon-v2 weights
    file or an importable extractor module. Returns a status dict with
    ``status`` in {"READY", "BLOCKED"} and the missing items.
    """
    images_dir = Path(images_dir) if images_dir else V3 / "data" / "raw"
    missing = []
    n_tiles = 0
    if images_dir.is_dir():
        n_tiles = sum(1 for _ in images_dir.rglob("*.tif"))
        n_tiles += sum(1 for _ in images_dir.rglob("*.tiff"))
        n_tiles += sum(1 for _ in images_dir.rglob("*.png"))
        n_tiles += sum(1 for _ in images_dir.rglob("*.jpg"))
    if n_tiles == 0:
        missing.append(
            "extracted raw tiles: no *.tif/*.png/*.jpg found under "
            f"{images_dir} (manifest paths data/raw/NCT_CRC_HE_100K/... "
            "do not exist locally; Drive holds only split archive parts, "
            "~15 GB total)")
    backbone_ok = False
    if backbone is not None:
        backbone_ok = Path(backbone).exists()
        if not backbone_ok:
            missing.append(f"Phikon-v2 backbone not found at {backbone}")
    else:
        missing.append(
            "Phikon-v2 backbone: no weights/extractor supplied "
            "(do NOT download it until images exist — there is nothing "
            "to run it on)")
    status = "READY" if not missing else "BLOCKED"
    return {"status": status, "images_dir": str(images_dir),
            "n_tiles_found": int(n_tiles), "backbone_ok": backbone_ok,
            "missing": missing}


def _softmax(logits):
    z = logits - logits.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def select_samples(logits_path=LOGITS, n_per_stratum=10, seed=0,
                   moderate_band=(0.70, 0.95)):
    """Select comparison sample IDs from stored reproduction logits.

    Strata per split (val, crcval): correct/high-conf (prob>=0.99),
    correct/moderate (0.70–0.95 — the band where v2 M8 could measure
    faithfulness; only 12 such correct val samples existed in v2),
    correct/low (<0.70), incorrect (any confidence), plus per-class
    incorrect oversampling for the weakest CRC-VAL classes (STR, MUS).
    Selection is seeded and deterministic. Returns a JSON-serialisable
    dict; image IDs map to manifest paths once tiles exist.
    """
    rng = np.random.default_rng(seed)
    d = np.load(logits_path)
    out = {"seed": seed, "n_per_stratum": n_per_stratum,
           "moderate_band": list(moderate_band), "splits": {}}
    for split in ("val", "crcval"):
        L = d[f"L_{split}"]          # (5 seeds, N, 9) reproduction logits
        y = d[f"y_{split}"]
        ids = d[f"ids_{split}"]
        probs = _softmax(L.mean(axis=0))  # ensemble-mean probs
        pred = probs.argmax(axis=1)
        conf = probs.max(axis=1)
        correct = pred == y
        strata = {}
        lo, hi = moderate_band
        masks = {
            "correct_high_conf": correct & (conf >= 0.99),
            "correct_moderate": correct & (conf >= lo) & (conf < hi),
            "correct_low": correct & (conf < lo),
            "incorrect": ~correct,
        }
        for name, mask in masks.items():
            idx = np.where(mask)[0]
            strata[name] = {"available": int(len(idx)),
                            "selected": _pick(rng, ids, idx, n_per_stratum)}
        # Weakest-class incorrect oversampling (CRC-VAL: STR F1 0.6853,
        # MUS 0.7241 in v2; val: too few errors for per-class strata).
        weak = {}
        for cls in ("STR", "MUS"):
            ci = CLASSES.index(cls)
            idx = np.where((~correct) & (y == ci))[0]
            weak[cls] = {"available": int(len(idx)),
                         "selected": _pick(rng, ids, idx, n_per_stratum)}
        strata["incorrect_weak_class"] = weak
        counts = {k: int(v) for k, v in
                  zip(["n", "n_correct", "n_incorrect"],
                      [len(y), int(correct.sum()), int((~correct).sum())])}
        out["splits"][split] = {"counts": counts, "strata": strata}
    return out


def _pick(rng, ids, idx, n):
    if len(idx) == 0:
        return []
    chosen = rng.choice(idx, size=min(n, len(idx)), replace=False)
    return [str(ids[i]) for i in sorted(chosen)]
