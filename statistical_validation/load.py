"""Artifact loading and alignment verification (Task A, part 1).

Loads the stored REPRODUCTION artifacts read-only and verifies that the
arrays line up: same sample order across logits, signals, labels and
ids, and agreement with the manifest. Also recomputes the seven V3
signals from the stored logits and compares them against the stored
signals.npz values, so any ordering or definition drift is caught
before any downstream analysis uses them.

Signal definitions (from trust_engine_v3/signals.py, verified here):
  conf / entropy / margin: from CALIBRATED ensemble-mean probs
    (ensemble-mean logits / T_ens, softmax).
  mi: mutual information across the 5 seeds, from RAW member probs
    (total entropy of the mean probs minus mean member entropy).
  energy: -logsumexp(calibrated ensemble-mean logits)
    (energy_score with T=1.0 on the temperature-divided logits).
  knn / maha: fitted on TRAIN embeddings only; cannot be recomputed
    from logits -- verified instead by range/consistency checks and by
    reproducing the V3 decision counts (Task A, part 3).
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logsumexp, softmax

from .metrics import ensemble_probs

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "trust_engine_v3" / "results"
CLASSES = ("ADI", "BACK", "DEB", "LYM", "MUC", "MUS", "NORM", "STR", "TUM")
SPLITS = ("calib", "val", "crcval")


def _entropy(p):
    p = np.asarray(p, dtype=np.float64)
    return -(p * np.log(np.clip(p, 1e-12, 1.0))).sum(axis=-1)


def _margin(p):
    s = np.sort(p, axis=-1)
    return s[..., -1] - s[..., -2]


def load_logits():
    """Stored REPRODUCTION logits + labels + ids per split."""
    d = np.load(RESULTS / "logits.npz")
    out = {}
    for s in SPLITS:
        out[s] = {
            "L": d[f"L_{s}"],          # (5, n, 9) raw member logits
            "y": d[f"y_{s}"],          # (n,) int labels
            "ids": d[f"ids_{s}"],      # (n,) image ids
        }
    return out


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


def load_manifest():
    df = pd.read_csv(ROOT / "data" / "manifest.csv")
    return df


def verify_alignment(logits, signals, manifest):
    """Check dimensions, id agreement with the manifest, and that the
    stored signals match a fresh recomputation from the logits.

    Returns a dict of checks; any failure is recorded, not raised, so
    the audit report can document it.
    """
    checks = {}
    for s in SPLITS:
        L, y, ids = logits[s]["L"], logits[s]["y"], logits[s]["ids"]
        sig = signals[s]
        n = len(y)
        checks[s] = {
            "n": int(n),
            "logits_shape_ok": bool(L.shape == (5, n, 9)),
            "signals_len_ok": bool(all(len(sig[k]) == n for k in
                                       ("conf", "entropy", "margin", "mi",
                                        "energy", "knn", "maha", "pred"))),
            "ids_unique": bool(len(np.unique(ids)) == n),
        }
        # manifest id agreement for this split
        m_ids = set(manifest.loc[manifest["split"] == s, "image_id"])
        checks[s]["manifest_n"] = int(len(m_ids))
        checks[s]["ids_match_manifest"] = bool(set(ids.tolist()) == m_ids)
        checks[s]["ids_in_manifest_only"] = int(len(set(ids.tolist()) - m_ids))
        checks[s]["manifest_only_ids"] = int(len(m_ids - set(ids.tolist())))
    # recompute ensemble signals from logits and compare with stored
    T = signals["T_ens"]
    maxdiff = {}
    for s in SPLITS:
        L, y = logits[s]["L"], logits[s]["y"]
        P_cal = ensemble_probs(L, temperature=T)
        P_raw_members = softmax(np.asarray(L, dtype=np.float64), axis=-1)
        Pm_raw = P_raw_members.mean(axis=0)
        mi = _entropy(Pm_raw) - _entropy(P_raw_members).mean(axis=0)
        Lmean_cal = np.asarray(L, dtype=np.float64).mean(axis=0) / T
        energy = -logsumexp(Lmean_cal, axis=1)
        recomputed = {
            "conf": P_cal.max(axis=1),
            "entropy": _entropy(P_cal),
            "margin": _margin(P_cal),
            "mi": mi,
            "energy": energy,
        }
        for k, v in recomputed.items():
            stored = signals[s][k]
            d = float(np.max(np.abs(np.asarray(v, dtype=np.float64)
                                    - np.asarray(stored, dtype=np.float64))))
            maxdiff[f"{s}_{k}"] = d
    # `pred` is NOT a function of the calibrated mean-logit probs: the
    # stored pred is the argmax of the MEAN OF MEMBER PROBABILITIES
    # (run_v3.py: softmax(logits, -1).mean(0).argmax(1)), while conf /
    # entropy / margin are read off the probabilities of the MEAN LOGITS.
    # Two legitimate ensemble rules that disagree on a few samples.
    # Report the disagreement explicitly instead of folding it into maxdiff.
    pred_rule = {}
    for s in SPLITS:
        L = logits[s]["L"]
        a_logit = np.asarray(L, dtype=np.float64).mean(axis=0).argmax(axis=1)
        a_prob = softmax(np.asarray(L, dtype=np.float64), axis=-1).mean(axis=0).argmax(axis=1)
        pred_rule[s] = {
            "n_diff_vs_argmax_mean_logits": int((signals[s]["pred"] != a_logit).sum()),
            "n_diff_vs_argmax_mean_probs": int((signals[s]["pred"] != a_prob).sum()),
        }
    checks["pred_rule"] = pred_rule
    checks["signal_recompute_max_abs_diff"] = maxdiff
    checks["T_ens"] = T
    checks["T_s0"] = signals["T_s0"]
    return checks


def load_claimed():
    """Previously reported numbers used as Task A comparison targets."""
    def _load(p):
        with open(p) as f:
            return json.load(f)
    return {
        "decide": _load(RESULTS / "decide.json"),
        "analysis": _load(RESULTS / "analysis.json"),
        "crcval": _load(RESULTS / "crcval.json"),
        "conformal": _load(ROOT / "conformal" / "results" / "conformal_results.json"),
        "risk_coverage": _load(ROOT / "risk_coverage" / "results" / "risk_coverage_results.json"),
    }
