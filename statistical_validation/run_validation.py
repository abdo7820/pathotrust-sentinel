"""Main runner for the Statistical Validation & Robustness Audit.

Tasks A-G (see METHOD.md for full definitions, protocols and seeds).
Read-only on all existing artifacts; writes only under
statistical_validation/results/.

Run:  venv/bin/python -m statistical_validation.run_validation
"""
import json
import time
from pathlib import Path

import numpy as np
from scipy.special import softmax

from . import bootstrap as B
from . import conformal_recheck as CR
from . import load as L
from . import metrics as M

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
FIGURES = RESULTS / "figures"
SEED = 0
N_BOOT = 2000
LEVEL = 0.95
COVERAGES = (0.5, 0.6, 0.7, 0.8, 0.9, 0.95)
RISK_TARGETS = (0.0, 0.001, 0.01)
METHODS = ("split", "aps", "raps")
ALPHAS = (0.1, 0.05)
# Ranking scores for Task D. Safety = higher is safer; risk scores are
# negated. v3_trust is the #4 rank-average trust score (recomputed here).
RANK_METHODS = ("conf", "entropy", "margin", "mi", "knn", "v3_trust")
SAFER_HIGH = ("conf", "margin")


def _percentile_ranks(values, reference):
    ref = np.sort(np.asarray(reference, dtype=np.float64))
    lo = np.searchsorted(ref, values, side="left")
    hi = np.searchsorted(ref, values, side="right")
    return (lo + 0.5 * (hi - lo)) / len(ref)


def v3_trust_score(signals, ref_signals):
    """Rank-average V3 trust score (higher = riskier). Re-implementation
    of the #4 definition: each of the 7 signals converted to a risk
    percentile rank against its CALIB reference (conf/margin inverted),
    then averaged."""
    ranks = []
    for s in ("conf", "entropy", "margin", "mi", "knn", "maha", "energy"):
        r = _percentile_ranks(signals[s], ref_signals[s])
        if s in SAFER_HIGH:
            r = 1.0 - r
        ranks.append(r)
    return np.mean(ranks, axis=0)


def safety_for(name, signals, ref_signals):
    """Safety value (higher = safer) for a ranking score."""
    if name == "v3_trust":
        return -v3_trust_score(signals, ref_signals)
    if name == "conf":
        return np.asarray(signals["conf"], dtype=np.float64)
    if name == "margin":
        return np.asarray(signals["margin"], dtype=np.float64)
    if name in ("entropy", "mi", "knn"):
        return -np.asarray(signals[name], dtype=np.float64)
    raise ValueError(f"unknown ranking score {name!r}")


def v3_categories(signals, thr):
    """Replicate the #2 V3 4-category rule from the 7 stored signals.

    Trigger directions: conf/margin trigger when BELOW threshold, all
    others when ABOVE. Categories: Reliable / Uncertain / OOD /
    Human Review Required.
    """
    n_unc = ((signals["conf"] < thr["conf"]).astype(int)
             + (signals["entropy"] > thr["entropy"]).astype(int)
             + (signals["margin"] < thr["margin"]).astype(int)
             + (signals["mi"] > thr["mi"]).astype(int))
    n_ood = ((signals["knn"] > thr["knn"]).astype(int)
             + (signals["maha"] > thr["maha"]).astype(int)
             + (signals["energy"] > thr["energy"]).astype(int))
    cats = np.full(len(n_unc), "Reliable Prediction", dtype=object)
    cats[(n_ood == 0) & (n_unc == 1)] = "Uncertain Prediction"
    cats[(n_ood >= 1) & (n_unc < 2)] = "OOD Detection"
    cats[n_unc >= 2] = "Human Review Required"
    return cats


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return o


def _save(name, obj):
    RESULTS.mkdir(parents=True, exist_ok=True)
    with open(RESULTS / name, "w") as f:
        json.dump(_jsonable(obj), f, indent=1)
    print(f"wrote {name}")


def main():
    t0 = time.time()
    print("== loading artifacts ==")
    logits = L.load_logits()
    signals = L.load_signals()
    manifest = L.load_manifest()
    claimed = L.load_claimed()
    T = signals["T_ens"]
    print(f"T_ens={T}  T_s0={signals['T_s0']}")

    # ---- Task A1: alignment + signal verification -------------------
    print("== Task A1: alignment ==")
    checks = L.verify_alignment(logits, signals, manifest)
    max_sig_diff = max(checks["signal_recompute_max_abs_diff"].values())
    print(f"max |recomputed - stored| signal diff = {max_sig_diff:.3e}")

    # Ensemble probabilities (calibrated primary, raw secondary).
    probs, probs_raw, y, pred, correct = {}, {}, {}, {}, {}
    for s in ("calib", "val", "crcval"):
        probs[s] = M.ensemble_probs(logits[s]["L"], temperature=T)
        probs_raw[s] = M.ensemble_probs(logits[s]["L"], temperature=1.0)
        y[s] = logits[s]["y"]
        pred[s] = probs[s].argmax(axis=1)
        correct[s] = pred[s] == y[s]
    # Headline predictions: the STORED pred (argmax of the MEAN OF MEMBER
    # PROBABILITIES, run_v3.py) is what #2/#4 used for accuracy, review
    # rates, errors caught and AURC correctness. pred_logit (argmax of
    # the calibrated MEAN-LOGIT probs) is a different ensemble rule that
    # disagrees on 0 calib / 1 val / 19 crcval samples; it is reported
    # as a sensitivity, not silently substituted.
    pred_logit = pred
    pred = {s: signals[s]["pred"] for s in ("calib", "val", "crcval")}
    correct = {s: pred[s] == y[s] for s in ("calib", "val", "crcval")}
    # Conformal probabilities use the temperature HARDCODED in
    # run_conformal.py (T=1.3098), which differs in the 5th decimal from
    # the stored exact fitted value (T_ens=1.30978). The sensitivity of
    # the conformal results to this rounding is measured in Task A4.
    T_CONF = 1.3098
    probs_conf = {s: M.ensemble_probs(logits[s]["L"], temperature=T_CONF)
                  for s in ("calib", "val", "crcval")}

    # ---- Task A2: recompute headline classification metrics --------
    print("== Task A2: headline metrics ==")
    metrics_out = {}
    for s in ("calib", "val", "crcval"):
        prf = M.per_class_prf(y[s], pred[s])
        metrics_out[s] = {
            "n": int(len(y[s])),
            "accuracy": M.accuracy(y[s], pred[s]),
            "macro_f1": M.macro_f1(y[s], pred[s]),
            "errors": int((~correct[s]).sum()),
            # Sensitivity: accuracy under the OTHER ensemble rule
            # (argmax of calibrated mean-logit probs). The headline
            # numbers above use the stored pred (probability averaging).
            "accuracy_logit_avg": M.accuracy(y[s], pred_logit[s]),
            "macro_f1_logit_avg": M.macro_f1(y[s], pred_logit[s]),
            "errors_logit_avg": int((pred_logit[s] != y[s]).sum()),
            "nll_calibrated": M.nll(probs[s], y[s]),
            "brier_calibrated": M.brier_score(probs[s], y[s]),
            "ece_calibrated_15bin": M.ece(probs[s], y[s])["ece"],
            "nll_raw": M.nll(probs_raw[s], y[s]),
            "brier_raw": M.brier_score(probs_raw[s], y[s]),
            "ece_raw_15bin": M.ece(probs_raw[s], y[s])["ece"],
            "per_class": prf,
        }
    # comparison vs analysis.json (ensemble numbers)
    an = claimed["analysis"]
    comp = {}
    for s in ("calib", "val", "crcval"):
        comp[s] = {
            "accuracy_claimed": an[s]["ensemble_acc"],
            "accuracy_recomputed": metrics_out[s]["accuracy"],
            "accuracy_abs_diff": abs(an[s]["ensemble_acc"] - metrics_out[s]["accuracy"]),
            "macro_f1_claimed": an[s]["ensemble_macro_f1"],
            "macro_f1_recomputed": metrics_out[s]["macro_f1"],
            "macro_f1_abs_diff": abs(an[s]["ensemble_macro_f1"] - metrics_out[s]["macro_f1"]),
            "errors_claimed": an[s]["ensemble_errors"],
            "errors_recomputed": metrics_out[s]["errors"],
        }
        for c in range(9):
            cf = an[s]["ensemble_per_class_f1"][c]
            rf = metrics_out[s]["per_class"][c]["f1"]
            comp[s][f"per_class_f1_max_abs_diff"] = max(
                comp[s].get("per_class_f1_max_abs_diff", 0.0), abs(cf - rf))
    metrics_out["comparison_vs_analysis_json"] = comp
    _save("verification_metrics.json", metrics_out)

    # ---- Task A3: V3 decision recheck -------------------------------
    print("== Task A3: V3 decisions ==")
    thr = claimed["decide"]["thresholds"]
    v3_out = {}
    for s in ("val", "crcval"):
        sig = {k: signals[s][k] for k in
               ("conf", "entropy", "margin", "mi", "knn", "maha", "energy")}
        cats = v3_categories(sig, thr)
        reliable = cats == "Reliable Prediction"
        flagged = ~reliable
        v3_out[s] = {
            "n": int(len(y[s])),
            "review_rate": float(flagged.mean()),
            "errors_caught": int((~correct[s])[flagged].sum()),
            "errors_total": int((~correct[s]).sum()),
            "reliable_n": int(reliable.sum()),
            "reliable_errors": int((~correct[s])[reliable].sum()),
            "reliable_error_rate": float((~correct[s])[reliable].mean()),
            "category_counts": {c: int((cats == c).sum()) for c in
                                ("Reliable Prediction", "Uncertain Prediction",
                                 "OOD Detection", "Human Review Required")},
            "category_errors": {c: int((~correct[s])[cats == c].sum()) for c in
                                ("Reliable Prediction", "Uncertain Prediction",
                                 "OOD Detection", "Human Review Required")},
        }
    v3_out["comparison"] = {
        "val_review_claimed": claimed["decide"]["val"]["review_rate"],
        "val_review_recomputed": v3_out["val"]["review_rate"],
        "val_errors_caught_claimed": claimed["decide"]["val"]["errors_caught"],
        "val_errors_caught_recomputed": v3_out["val"]["errors_caught"],
        "crcval_review_claimed": claimed["crcval"]["v3"]["review_rate"],
        "crcval_review_recomputed": v3_out["crcval"]["review_rate"],
        "crcval_errors_caught_claimed": claimed["crcval"]["v3"]["errors_caught"],
        "crcval_errors_caught_recomputed": v3_out["crcval"]["errors_caught"],
    }
    _save("verification_v3_decisions.json", v3_out)

    # ---- Task A4: conformal recheck (independent implementation) -----
    print("== Task A4: conformal recheck ==")
    conf_out = {"meta": {"temperature_conformal": T_CONF,
                         "temperature_stored_exact": T,
                         "seed": SEED,
                         "protocol": "fresh default_rng(0) per (method, alpha); "
                         "fit consumes calib draws, then predict calib->val->crcval"}}
    for prob_key, P in (("calibrated", probs_conf), ("raw", probs_raw)):
        conf_out[prob_key] = {}
        for method in METHODS:
            for alpha in ALPHAS:
                pred_c = CR.IndependentConformal(method, alpha, seed=SEED)
                pred_c.fit(P["calib"], y["calib"])
                res = {"qhat": pred_c.qhat, "n_calib": int(len(y["calib"]))}
                for s in ("calib", "val", "crcval"):
                    sets = pred_c.predict_sets(P[s])
                    res[s] = M.evaluate_sets(sets, y[s])
                    # keep covered/size arrays for bootstrap (in-memory only)
                    res[s]["_covered"] = sets[np.arange(len(y[s])), y[s]]
                    res[s]["_size"] = sets.sum(axis=1)
                conf_out[prob_key][f"{method}_a{alpha}"] = res
        # deterministic APS + top-1 baseline
        for alpha in ALPHAS:
            pred_c = CR.IndependentConformal("aps", alpha, seed=SEED, randomized=False)
            pred_c.fit(P["calib"], y["calib"])
            res = {"qhat": pred_c.qhat, "n_calib": int(len(y["calib"]))}
            for s in ("calib", "val", "crcval"):
                sets = pred_c.predict_sets(P[s])
                res[s] = M.evaluate_sets(sets, y[s])
                res[s]["_covered"] = sets[np.arange(len(y[s])), y[s]]
                res[s]["_size"] = sets.sum(axis=1)
            conf_out[prob_key][f"aps-det_a{alpha}"] = res
        base = {}
        for s in ("calib", "val", "crcval"):
            sets = CR.top1_sets(P[s])
            base[s] = M.evaluate_sets(sets, y[s])
            base[s]["_covered"] = sets[np.arange(len(y[s])), y[s]]
            base[s]["_size"] = sets.sum(axis=1)
        conf_out[prob_key]["top1"] = base
    # comparison vs claimed conformal_results.json
    cc = claimed["conformal"]
    conf_comp = {}
    for prob_key in ("calibrated", "raw"):
        for key, mine in conf_out[prob_key].items():
            if key not in cc[prob_key]:
                conf_comp[f"{prob_key}.{key}"] = "claimed entry missing"
                continue
            theirs = cc[prob_key][key]
            entry = {}
            if "qhat" in theirs and "qhat" in mine:
                entry = {"qhat_claimed": theirs["qhat"], "qhat_mine": mine["qhat"],
                         "qhat_abs_diff": abs(theirs["qhat"] - mine["qhat"])}
            for s in ("calib", "val", "crcval"):
                entry[f"{s}_coverage_claimed"] = theirs[s]["coverage"]
                entry[f"{s}_coverage_mine"] = mine[s]["coverage"]
                entry[f"{s}_coverage_abs_diff"] = abs(theirs[s]["coverage"] - mine[s]["coverage"])
                entry[f"{s}_size_claimed"] = theirs[s]["mean_size"]
                entry[f"{s}_size_mine"] = mine[s]["mean_size"]
                entry[f"{s}_size_abs_diff"] = abs(theirs[s]["mean_size"] - mine[s]["mean_size"])
                pc = max(abs(a["coverage"] - b["coverage"])
                         for a, b in zip(theirs[s]["per_class"], mine[s]["per_class"]))
                entry[f"{s}_per_class_cov_max_abs_diff"] = pc
            conf_comp[f"{prob_key}.{key}"] = entry
    conf_out["comparison_vs_claimed"] = conf_comp
    # Sensitivity: same conformal runs with the stored EXACT temperature
    # (T_ens) instead of the hardcoded 1.3098 used by #3.
    sens = {"stored_exact_T": T, "hardcoded_T": T_CONF}
    for method in ("aps", "split"):
        for alpha in ALPHAS:
            pred_c = CR.IndependentConformal(method, alpha, seed=SEED)
            pred_c.fit(probs["calib"], y["calib"])
            for s in ("val", "crcval"):
                sets = pred_c.predict_sets(probs[s])
                ev = M.evaluate_sets(sets, y[s])
                ref = conf_out["calibrated"][f"{method}_a{alpha}"][s]
                sens[f"{method}_a{alpha}.{s}"] = {
                    "coverage_exact_T": ev["coverage"],
                    "coverage_hardcoded_T": ref["coverage"],
                    "coverage_abs_diff": abs(ev["coverage"] - ref["coverage"]),
                    "size_exact_T": ev["mean_size"],
                    "size_hardcoded_T": ref["mean_size"],
                    "size_abs_diff": abs(ev["mean_size"] - ref["mean_size"]),
                }
    conf_out["temperature_sensitivity"] = sens
    # strip in-memory arrays before saving
    def _strip(o):
        if isinstance(o, dict):
            return {k: _strip(v) for k, v in o.items()
                    if not (isinstance(k, str) and k.startswith("_"))}
        if isinstance(o, list):
            return [_strip(v) for v in o]
        return o
    _save("verification_conformal.json", _strip(conf_out))
    print(f"conformal recheck done in {time.time() - t0:.1f}s")

    # ---- Task B: metadata audit (cluster identifiers) ---------------
    print("== Task B: metadata audit ==")
    m = manifest
    suffix_100k = set(m.loc[m["split"] != "crcval", "image_id"].str.split("-").str[-1])
    suffix_crc = set(m.loc[m["split"] == "crcval", "image_id"].str.split("-").str[-1])
    path_dirs = sorted(set("/".join(p.split("/")[:-1]) for p in m["path"]))
    meta_out = {
        "n_rows": int(len(m)),
        "columns": list(m.columns),
        "patient_id_unique_values": sorted(m["patient_id"].astype(str).unique().tolist()),
        "n_samples_without_patient_id": int((m["patient_id"].astype(str) == "unknown").sum()),
        "n_unique_patients_recoverable": 0,
        "n_unique_slides_recoverable": 0,
        "path_directories": path_dirs,
        "path_contains_slide_info": False,
        "crcval_ids_match_TCGA_tag_pattern": bool(
            m.loc[m["split"] == "crcval", "image_id"].str.match(r"^[A-Z]+-TCGA-[A-Z]{8}$").all()),
        "suffix_shared_between_100k_and_crcval": int(len(suffix_100k & suffix_crc)),
        "suffix_in_more_than_one_class": int(
            m.assign(suffix=m["image_id"].str.split("-").str[-1])
             .groupby("suffix")["class"].nunique().gt(1).sum()),
        "per_split_cluster_ids_available": {s: False for s in ("train", "val", "calib", "crcval")},
        "patient_level_bootstrap_possible": False,
        "slide_level_bootstrap_possible": False,
        "verdict": ("No patient or slide identifiers exist in the manifest, "
                    "filenames, or paths. patient_id is 'unknown' for all "
                    "107,180 rows; the CRC-VAL 'TCGA' token is a source tag, "
                    "not a barcode; the 8-character suffixes are unique "
                    "random-looking strings with no shared values between "
                    "datasets or classes. Patient/slide-level resampling is "
                    "NOT possible. All intervals in this audit are "
                    "image-level (tile-level) and exploratory."),
    }
    _save("verification_metadata.json", meta_out)

    # ---- Tasks C/D/F: bootstrap (image-level, exploratory) ---------
    print("== Tasks C/D/F: bootstrap ==")
    # Precompute per-split safety arrays for the ranking scores.
    safety, v3trust = {}, {}
    for s in ("calib", "val", "crcval"):
        sig = {k: signals[s][k] for k in
               ("conf", "entropy", "margin", "mi", "knn", "maha", "energy")}
        ref = {k: signals["calib"][k] for k in
               ("conf", "entropy", "margin", "mi", "knn", "maha", "energy")}
        v3trust[s] = v3_trust_score(sig, ref)
        safety[s] = {name: safety_for(name, sig, ref) for name in RANK_METHODS}
    conf_keys = ["split_a0.1", "split_a0.05", "aps_a0.1", "aps_a0.05",
                 "raps_a0.1", "raps_a0.05"]

    def _summ(draws, point):
        ci = B.percentile_ci(np.asarray(draws, dtype=np.float64), level=LEVEL)
        return {"point": float(point), "boot_mean": ci["mean"],
                "boot_se": ci["se"], "lo": ci["lo"], "hi": ci["hi"],
                "level": LEVEL, "n_reps": int(len(draws)),
                "unit": "tile (image-level, exploratory)",
                "clustering_respected": False}

    boot_out, rc_out, stab_out = {}, {}, {}
    for si, s in enumerate(("val", "crcval")):
        n = len(y[s])
        rng = np.random.default_rng(SEED + si)  # val: seed 0, crcval: seed 1
        P = probs[s]
        p_true = P[np.arange(n), y[s]]
        conf_b0 = P.max(axis=1)
        # full-sample point estimates for the ranking scores
        rc = {}
        for name in RANK_METHODS:
            sf = safety[s][name]
            rc[name] = {
                "aurc": M.aurc(sf, correct[s]),
                "oracle_aurc": M.oracle_aurc(int((~correct[s]).sum()), n),
                "excess_aurc": M.excess_aurc(sf, correct[s]),
                "risk_at_coverage": {f"{int(c*100)}%": M.risk_at_coverage(sf, correct[s], c)
                                     for c in COVERAGES},
                "coverage_at_risk": {f"{t}": M.coverage_at_risk(sf, correct[s], t)
                                     for t in RISK_TARGETS},
            }
        rc_out[s] = rc
        # bootstrap accumulators
        acc_d, f1_d, nll_d, brier_d, ece_d = [], [], [], [], []
        rec_d = {c: [] for c in range(9)}
        prec_d = {c: [] for c in range(9)}
        aurc_d = {name: [] for name in RANK_METHODS}
        risk_d = {name: {f"{int(c*100)}%": [] for c in COVERAGES} for name in RANK_METHODS}
        cov_d = {k: [] for k in conf_keys}
        size_d = {k: [] for k in conf_keys}
        rank_counts = {name: np.zeros(len(RANK_METHODS), dtype=int) for name in RANK_METHODS}
        for _ in range(N_BOOT):
            idx = rng.integers(0, n, n)
            yb, pb = y[s][idx], pred[s][idx]
            cb = correct[s][idx]
            acc_d.append(float((yb == pb).mean()))
            cm = M.confusion_matrix(yb, pb)
            tp = np.diag(cm).astype(float)
            fp = cm.sum(axis=0) - tp
            fn = cm.sum(axis=1) - tp
            prec = np.where(tp + fp > 0, tp / np.maximum(tp + fp, 1), 0.0)
            rec = np.where(tp + fn > 0, tp / np.maximum(tp + fn, 1), 0.0)
            f1 = np.where(prec + rec > 0, 2 * prec * rec / np.maximum(prec + rec, 1e-12), 0.0)
            f1_d.append(float(f1.mean()))
            for c in range(9):
                rec_d[c].append(float(rec[c]))
                prec_d[c].append(float(prec[c]))
            pt = p_true[idx]
            nll_d.append(float(-np.log(np.clip(pt, 1e-15, 1.0)).mean()))
            brier_d.append(float(((P[idx] ** 2).sum(axis=1) - 2 * pt + 1).mean()))
            cf_b = conf_b0[idx]
            edges = np.linspace(0, 1, 16)
            bidx = np.clip(np.digitize(cf_b, edges[1:-1]), 0, 14)
            cnt = np.bincount(bidx, minlength=15).astype(float)
            accb = np.bincount(bidx, weights=cb.astype(float), minlength=15) / np.maximum(cnt, 1)
            cfb = np.bincount(bidx, weights=cf_b, minlength=15) / np.maximum(cnt, 1)
            ece_d.append(float((cnt / n * np.abs(accb - cfb)).sum()))
            aurcs_rep = {}
            for name in RANK_METHODS:
                sf = safety[s][name][idx]
                order = np.argsort(-sf, kind="stable")
                co = cb[order]
                e = np.cumsum(~co)
                risk = e / np.arange(1, n + 1)
                aurcs_rep[name] = float(risk.mean())
                aurc_d[name].append(aurcs_rep[name])
                for c in COVERAGES:
                    k = int(round(c * n))
                    risk_d[name][f"{int(c*100)}%"].append(float(risk[k - 1]))
            ranked = sorted(RANK_METHODS, key=lambda nm: aurcs_rep[nm])
            for r, nm in enumerate(ranked):
                rank_counts[nm][r] += 1
            for k in conf_keys:
                cov = conf_out["calibrated"][k][s]["_covered"]
                siz = conf_out["calibrated"][k][s]["_size"]
                cov_d[k].append(float(cov[idx].mean()))
                size_d[k].append(float(siz[idx].mean()))
        # summarize
        entry = {
            "n": n, "seed": SEED + si, "n_reps": N_BOOT, "level": LEVEL,
            "unit": "tile (image-level, exploratory)",
            "clustering_respected": False,
            "accuracy": _summ(acc_d, metrics_out[s]["accuracy"]),
            "macro_f1": _summ(f1_d, metrics_out[s]["macro_f1"]),
            "nll": _summ(nll_d, metrics_out[s]["nll_calibrated"]),
            "brier": _summ(brier_d, metrics_out[s]["brier_calibrated"]),
            "ece": _summ(ece_d, metrics_out[s]["ece_calibrated_15bin"]),
            "per_class_recall": {M.CLASSES[c]: _summ(rec_d[c], metrics_out[s]["per_class"][c]["recall"])
                                 for c in range(9)},
            "per_class_precision": {M.CLASSES[c]: _summ(prec_d[c], metrics_out[s]["per_class"][c]["precision"])
                                    for c in range(9)},
            "aurc": {name: _summ(aurc_d[name], rc[name]["aurc"]) for name in RANK_METHODS},
            "risk_at_coverage": {
                name: {c: _summ(risk_d[name][c], rc[name]["risk_at_coverage"][c]["risk"])
                       for c in (f"{int(v*100)}%" for v in COVERAGES)}
                for name in RANK_METHODS},
            "conformal": {k: {
                "coverage": _summ(cov_d[k], conf_out["calibrated"][k][s]["coverage"]),
                "mean_size": _summ(size_d[k], conf_out["calibrated"][k][s]["mean_size"]),
            } for k in conf_keys},
            "aurc_rank_counts": {name: [int(v) for v in rank_counts[name]]
                                 for name in RANK_METHODS},
            "aurc_rank1_frac": {name: float(rank_counts[name][0] / N_BOOT)
                                for name in RANK_METHODS},
        }
        # paired AURC differences (same resamples -> paired)
        pairs = {}
        for i, a in enumerate(RANK_METHODS):
            for bname in RANK_METHODS[i + 1:]:
                d = B.paired_difference_ci(np.asarray(aurc_d[a]),
                                           np.asarray(aurc_d[bname]), level=LEVEL)
                pairs[f"{a}_minus_{bname}"] = d
        entry["aurc_paired_differences"] = pairs
        # V3 reliable-set error rate: exact Clopper-Pearson (0 events)
        rel = v3_out[s]
        cp = B.clopper_pearson(rel["reliable_errors"], rel["reliable_n"], level=LEVEL)
        entry["v3_reliable_error_rate"] = {
            "point": rel["reliable_error_rate"], "reliable_n": rel["reliable_n"],
            "reliable_errors": rel["reliable_errors"],
            "clopper_pearson_lo": cp["lo"], "clopper_pearson_hi": cp["hi"],
            "level": LEVEL,
            "method": "exact Clopper-Pearson (bootstrap percentile is degenerate at 0 events)",
        }
        boot_out[s] = entry
        stab_out[s] = {
            "aurc_rank1_frac": entry["aurc_rank1_frac"],
            "aurc_rank_counts": entry["aurc_rank_counts"],
            "note": ("Rank stability across bootstrap resamples measures "
                     "sampling variability of the ranking, NOT generalisation "
                     "to unseen hospitals or patients."),
        }
    _save("bootstrap_cis.json", boot_out)
    _save("risk_coverage.json", {"definitions": {
        "aurc": "AURC = (1/N) * sum_k e_k/k, e_k = errors among k safest (exact, every k); safety higher = safer; ties stable input order on full sample",
        "risk": "empirical classification error among accepted samples",
        "risk_at_coverage": "k = round(coverage*N) safest samples",
        "coverage_at_risk": "largest coverage with selective risk <= target",
        "v3_trust": "mean of 7 signals' risk percentile ranks vs CALIB (conf/margin inverted); recomputed here, not re-fit on CRC-VAL",
        "note": "No method is selected on CRC-VAL; CRC-VAL comparisons are reporting only. The V3 count-based rule is unchanged.",
    }, "splits": rc_out})
    _save("stability.json", stab_out)
    print(f"bootstrap done in {time.time() - t0:.1f}s")

    # ---- Task D comparison vs claimed #4 AURC -----------------------
    print("== Task D: compare vs #4 ==")
    rc4 = claimed["risk_coverage"]
    dcomp = {}
    for s in ("val", "crcval"):
        for name in ("conf", "entropy", "mi", "knn", "v3_trust"):
            mine = rc_out[s][name]["aurc"]
            theirs = rc4["ens"][s][name]["aurc"]
            dcomp[f"{s}.{name}"] = {"claimed": theirs, "mine": mine,
                                    "abs_diff": abs(theirs - mine)}
    _save("verification_aurc.json", dcomp)

    # ---- Task E: signal correlations -------------------------------
    print("== Task E: correlations ==")
    from scipy.stats import spearmanr
    sig7 = ("conf", "entropy", "margin", "mi", "knn", "maha", "energy")
    corr_out = {}
    for s in ("val", "crcval"):
        X = np.stack([np.asarray(signals[s][k], dtype=np.float64) for k in sig7], axis=1)
        pear = np.corrcoef(X, rowvar=False)
        spear, _ = spearmanr(X)
        corr_out[s] = {
            "signals": list(sig7),
            "pearson": [[float(v) for v in row] for row in pear],
            "spearman": [[float(v) for v in row] for row in spear],
        }
    _save("correlations.json", corr_out)
    # heatmap figure (Spearman)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), constrained_layout=True)
    for ax, s in zip(axes, ("val", "crcval")):
        mat = np.asarray(corr_out[s]["spearman"])
        im = ax.imshow(mat, vmin=-1, vmax=1, cmap="RdBu_r")
        ax.set_xticks(range(7))
        ax.set_yticks(range(7))
        ax.set_xticklabels(sig7, rotation=45, ha="right")
        ax.set_yticklabels(sig7)
        ax.set_title(f"Spearman correlations — {s.upper()} (n={len(y[s])})", pad=8)
        for i in range(7):
            for j in range(7):
                ax.text(j, i, f"{mat[i, j]:.2f}", ha="center", va="center",
                        fontsize=8, color="white" if abs(mat[i, j]) > 0.6 else "black")
    fig.colorbar(im, ax=axes, shrink=0.85, pad=0.02, label="Spearman rho")
    fig.savefig(FIGURES / "correlation_heatmap_spearman.png", dpi=150)
    plt.close(fig)
    print("wrote figures/correlation_heatmap_spearman.png")

    # ---- Task G: class-wise external evaluation --------------------
    print("== Task G: class-wise ==")
    class_out = {"note": ("Task text as received was truncated mid-sentence after "
                          "'conformal coverage, if'. The list was completed as: "
                          "conformal coverage (from the corrected #3 results, "
                          "independently recomputed here) + a brief interpretation. "
                          "No other items were assumed."),
                 "classes": {}}
    for cls_name in ("STR", "MUS", "ADI"):
        c = M.CLASSES.index(cls_name)
        entry = {}
        for s in ("crcval", "val"):
            mask = y[s] == c
            ys, ps = y[s][mask], pred[s][mask]
            errs = int((ys != ps).sum())
            prf = M.per_class_prf(y[s], pred[s])[c]
            sub = {"n": int(mask.sum()), "errors": errs,
                   "recall": prf["recall"], "precision": prf["precision"],
                   "f1": prf["f1"], "error_rate": 1.0 - prf["recall"]}
            # uncertainty distributions, correct vs errors (within class)
            for sig_name in ("entropy", "mi", "knn"):
                arr = signals[s][sig_name][mask]
                ok = ys == ps
                sub[f"{sig_name}_correct_median"] = float(np.median(arr[ok])) if ok.any() else None
                sub[f"{sig_name}_correct_iqr"] = [float(v) for v in np.quantile(arr[ok], [0.25, 0.75])] if ok.any() else None
                sub[f"{sig_name}_error_median"] = float(np.median(arr[~ok])) if (~ok).any() else None
                sub[f"{sig_name}_error_iqr"] = [float(v) for v in np.quantile(arr[~ok], [0.25, 0.75])] if (~ok).any() else None
            # within-class selective risk (entropy ranking) at 50/80/90%
            sf = -np.asarray(signals[s]["entropy"][mask], dtype=np.float64)
            sub["within_class_selective_risk_entropy"] = {
                f"{int(cv*100)}%": M.risk_at_coverage(sf, ys == ps, cv) for cv in (0.5, 0.8, 0.9)}
            # conformal coverage per class (recomputed sets, calibrated)
            cc = {}
            for key in ("aps_a0.05", "split_a0.1"):
                pc = [d for d in conf_out["calibrated"][key][s]["per_class"]
                      if d["class"] == cls_name][0]
                cov = pc["coverage"]
                n_c = pc["n"]
                k_c = int(round(cov * n_c))
                cp = B.clopper_pearson(k_c, n_c, level=LEVEL)
                cc[key] = {"coverage": cov, "mean_size": pc["mean_size"], "n": n_c,
                           "clopper_pearson_lo": cp["lo"], "clopper_pearson_hi": cp["hi"]}
            sub["conformal_coverage"] = cc
            # bootstrap CI for class recall (from the bootstrap loop)
            sub["recall_bootstrap_ci"] = boot_out[s]["per_class_recall"][cls_name]
            entry[s] = sub
        class_out["classes"][cls_name] = entry
    _save("classwise.json", class_out)

    summary = {
        "meta": {"seed": SEED, "n_boot": N_BOOT, "level": LEVEL,
                 "unit": "tile (image-level, exploratory)",
                 "clustering_respected": False,
                 "note": "All intervals exploratory: no patient/slide IDs exist, "
                         "so no interval here is a patient-level interval."},
        "alignment": checks,
        "taskA_metrics": metrics_out["comparison_vs_analysis_json"],
        "taskA_v3": v3_out["comparison"],
        "taskA_conformal_max_abs_diff": {
            k: max(v[f"{s}_coverage_abs_diff"] for s in ("calib", "val", "crcval"))
            for k, v in conf_out["comparison_vs_claimed"].items()
            if isinstance(v, dict) and "calib_coverage_abs_diff" in v},
        "taskD_aurc_max_abs_diff": max(v["abs_diff"] for v in dcomp.values()),
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    _save("summary.json", summary)
    print(f"ALL DONE in {time.time() - t0:.1f}s")
    return summary


if __name__ == "__main__":
    main()
