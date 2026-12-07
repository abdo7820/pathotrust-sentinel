"""Loading for Statistical Evaluation (#7).

Reads the stored REPRODUCTION artifacts read-only (logits.npz,
signals.npz, decide.json, analysis.json) plus the audit's result JSONs
for reuse. No model .pkl is ever loaded; no embedding is regenerated.
"""
import json
from pathlib import Path

import numpy as np
from scipy.special import softmax

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "trust_engine_v3" / "results"
AUDIT_RESULTS = ROOT / "statistical_validation" / "results"
CLASSES = ("ADI", "BACK", "DEB", "LYM", "MUC", "MUS", "NORM", "STR", "TUM")
SPLITS = ("calib", "val", "crcval")
SIGNALS = ("conf", "entropy", "margin", "mi", "knn", "maha", "energy")


def load_logits():
    """Stored 5-seed raw logits + labels + ids per split."""
    d = np.load(RESULTS / "logits.npz")
    return {s: {"L": d[f"L_{s}"], "y": d[f"y_{s}"], "ids": d[f"ids_{s}"]}
            for s in SPLITS}


def load_signals():
    """Stored V3 signals per split (ensemble + seed-0 variants)."""
    d = np.load(RESULTS / "signals.npz")
    out = {"T_ens": float(d["T_ens"][0]), "T_s0": float(d["T_s0"][0])}
    for s in SPLITS:
        out[s] = {k: d[f"{s}_{k}"] for k in
                  ("conf", "entropy", "margin", "mi", "energy", "knn",
                   "maha", "pred", "s0_conf", "s0_entropy", "s0_margin",
                   "s0_mi", "s0_energy", "s0_knn", "s0_maha", "s0_pred")}
    return out


def ensemble_probs(member_logits, temperature=1.0):
    """Logit-averaging rule: softmax of temperature-divided mean logits.

    This is the probability rule behind conf/entropy/margin/NLL/Brier/
    ECE/conformal (audit METHOD.md). The headline accuracy/F1/pred use
    the OTHER rule (prob-averaging, stored ``pred``); keep them apart.
    """
    Lmean = np.asarray(member_logits, dtype=np.float64).mean(axis=0)
    return softmax(Lmean / temperature, axis=-1)


def prob_avg_pred(member_logits):
    """Prob-averaging rule: argmax of the mean of member softmax probs."""
    P = softmax(np.asarray(member_logits, dtype=np.float64), axis=-1)
    return P.mean(axis=0).argmax(axis=1)


def load_json(path):
    with open(path) as f:
        return json.load(f)


def load_audit(name):
    """One of the audit's result JSONs, e.g. 'bootstrap_cis.json'."""
    return load_json(AUDIT_RESULTS / name)


def load_decide():
    return load_json(RESULTS / "decide.json")


def load_analysis():
    return load_json(RESULTS / "analysis.json")
