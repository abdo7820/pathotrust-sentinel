"""Run improvement #3 end to end (conformal prediction).

Inputs (read-only, already staged by #2 -- no retraining, no .pkl loads):
  trust_engine_v3/results/logits.npz   REPRODUCTION 5-seed MLP logits
  trust_engine_v3/results/signals.npz  7 V3 signals per split
  trust_engine_v3/results/decide.json  frozen V3 thresholds + val counts

Protocol:
  * Probabilities = ensemble-mean logits, temperature T=1.3098 fitted on
    calib (primary) and raw T=1.0 (alternative, reported for comparison).
  * Each (method, alpha) fitted on CALIB (10,004) only, evaluated on VAL
    (10,002). CRC-VAL: ONE frozen evaluation for reporting only, never
    tuned or selected on.
  * RAPS primary hyperparams are the paper defaults k_reg=1, lam=0.01
    (no tuning); a calib-only sensitivity grid is reported separately.
  * APS/RAPS use the randomised score with fixed seed 0.

Output: conformal/results/conformal_results.json
Run:  venv/bin/python -m conformal.run_conformal
"""
import json
import time
from pathlib import Path

import numpy as np

from conformal.conformal import ConformalPredictor, top1_sets
from conformal.evaluate import conditional_coverage, evaluate_sets, v3_categories
from conformal.scores import CLASSES, ensemble_probs

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = Path(__file__).resolve().parent / "results"
T_ENS = 1.3098  # ensemble temperature fitted on calib (#2, signals.npz T_ens)
ALPHAS = (0.1, 0.05)
METHODS = ("split", "aps", "raps")
SEED = 0


def load_probs():
    """Ensemble-mean probabilities (calibrated + raw) for all splits."""
    d = np.load(ROOT / "trust_engine_v3" / "results" / "logits.npz")
    assert d["L_calib"].shape == (5, 10004, 9)
    assert d["L_val"].shape == (5, 10002, 9)
    assert d["L_crcval"].shape == (5, 7180, 9)
    out = {}
    for split in ("calib", "val", "crcval"):
        L = d[f"L_{split}"]
        out[split] = {
            "calibrated": ensemble_probs(L, temperature=T_ENS),
            "raw": ensemble_probs(L, temperature=1.0),
            "y": d[f"y_{split}"],
        }
    return out


def evaluate_all(data, prob_key):
    """All methods x alphas on one probability variant (calibrated/raw)."""
    out = {}
    for method in METHODS:
        for alpha in ALPHAS:
            pred = ConformalPredictor(method, alpha, seed=SEED)
            pred.fit(data["calib"][prob_key], data["calib"]["y"])
            res = {"qhat": pred.qhat, "n_calib": pred.n_calib}
            for split in ("calib", "val", "crcval"):
                sets = pred.predict_sets(data[split][prob_key])
                res[split] = evaluate_sets(sets, data[split]["y"])
            out[f"{method}_a{alpha}"] = res
    # deterministic APS (no randomisation) as a secondary check
    for alpha in ALPHAS:
        pred = ConformalPredictor("aps", alpha, seed=SEED, randomized=False)
        pred.fit(data["calib"][prob_key], data["calib"]["y"])
        res = {"qhat": pred.qhat, "n_calib": pred.n_calib}
        for split in ("calib", "val", "crcval"):
            res[split] = evaluate_sets(
                pred.predict_sets(data[split][prob_key]), data[split]["y"])
        out[f"aps-det_a{alpha}"] = res
    # top-1 baseline (coverage == accuracy)
    base = {}
    for split in ("calib", "val", "crcval"):
        base[split] = evaluate_sets(top1_sets(data[split][prob_key]),
                                    data[split]["y"])
    out["top1"] = base
    return out


def v3_conditional(data, prob_key):
    """Coverage conditional on the #2 V3 decision (VAL only).

    Reliable subset has 0 top-1 errors, so conformal coverage there is
    expected ~1 minus the empty-set rate; the flagged subset holds all
    10 val errors, so coverage there is expected to be much lower.
    """
    sig = np.load(ROOT / "trust_engine_v3" / "results" / "signals.npz")
    signals = {k: sig[f"val_{k}"] for k in
               ("conf", "entropy", "margin", "mi", "knn", "maha", "energy")}
    cats = v3_categories(signals)
    out = {}
    for method in METHODS:
        for alpha in ALPHAS:
            pred = ConformalPredictor(method, alpha, seed=SEED)
            pred.fit(data["calib"][prob_key], data["calib"]["y"])
            sets = pred.predict_sets(data["val"][prob_key])
            groups = {
                "Reliable": cats == "Reliable Prediction",
                "Flagged (any non-Reliable)": cats != "Reliable Prediction",
            }
            for c in ("Uncertain Prediction", "OOD Detection",
                      "Human Review Required"):
                groups[c] = cats == c
            out[f"{method}_a{alpha}"] = conditional_coverage(
                sets, data["val"]["y"], groups)
    return out


def raps_sensitivity(data, prob_key):
    """Calib-only sensitivity of RAPS (k_reg, lam): mean set size on
    CALIB at the target coverage. Reported, NOT used for selection --
    the primary RAPS run uses the paper defaults k_reg=1, lam=0.01."""
    out = {}
    for k_reg in (1, 2, 5):
        for lam in (0.001, 0.01, 0.1):
            for alpha in ALPHAS:
                pred = ConformalPredictor("raps", alpha, seed=SEED,
                                          k_reg=k_reg, lam=lam)
                pred.fit(data["calib"][prob_key], data["calib"]["y"])
                ev = evaluate_sets(pred.predict_sets(data["calib"][prob_key]),
                                   data["calib"]["y"])
                out[f"k{k_reg}_lam{lam}_a{alpha}"] = {
                    "qhat": pred.qhat, "calib_coverage": ev["coverage"],
                    "calib_mean_size": ev["mean_size"],
                    "calib_singleton_frac": ev["singleton_frac"],
                }
    return out


def main():
    t0 = time.time()
    data = load_probs()
    results = {
        "meta": {
            "temperature": T_ENS,
            "temperature_source": "ensemble T fitted on calib in #2",
            "alphas": list(ALPHAS),
            "methods": list(METHODS),
            "seed": SEED,
            "raps_primary": {"k_reg": 1, "lam": 0.01,
                             "note": "paper defaults, not tuned"},
            "classes": list(CLASSES),
            "n": {"calib": 10004, "val": 10002, "crcval": 7180},
            "caveat": ("val metrics are optimistic: same-slide tiles "
                       "likely mix across train/val/calib (#1); only "
                       "CRC-VAL is a clean generalisation estimate"),
        },
        "calibrated": evaluate_all(data, "calibrated"),
        "raw": evaluate_all(data, "raw"),
        "v3_conditional_val_calibrated": v3_conditional(data, "calibrated"),
        "v3_conditional_val_raw": v3_conditional(data, "raw"),
        "raps_sensitivity_calib_calibrated": raps_sensitivity(data, "calibrated"),
        "seconds": None,
    }
    results["seconds"] = round(time.time() - t0, 1)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / "conformal_results.json"
    path.write_text(json.dumps(results, indent=2))
    print(f"wrote {path} in {results['seconds']} s")
    # headline summary
    for prob_key in ("calibrated", "raw"):
        print(f"\n== {prob_key} (T={T_ENS if prob_key == 'calibrated' else 1.0}) ==")
        for method in METHODS:
            for alpha in ALPHAS:
                r = results[prob_key][f"{method}_a{alpha}"]
                v, c = r["val"], r["crcval"]
                print(f"{method:6s} a={alpha}: VAL cov {v['coverage']:.4f} "
                      f"size {v['mean_size']:.3f} | CRC-VAL cov "
                      f"{c['coverage']:.4f} size {c['mean_size']:.3f}")
        t1 = results[prob_key]["top1"]
        print(f"top1   : VAL cov {t1['val']['coverage']:.4f} | "
              f"CRC-VAL cov {t1['crcval']['coverage']:.4f}")


if __name__ == "__main__":
    main()
