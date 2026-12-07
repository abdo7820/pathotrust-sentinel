"""Runner for Statistical Evaluation (#7).

Run:  cd workspace/medtrust-v3 && venv/bin/python -m statistical_evaluation.run_statistical_evaluation

Writes results/statistical_evaluation_results.json + figures under
results/figures/. Read-only on every other folder. No model .pkl is
loaded; no threshold is fitted on CRC-VAL; CRC-VAL is frozen reporting
only (bootstrap resampling of CRC-VAL for CIs is reporting, not
selection — the same stance as the audit).

Bootstrap sizes (justified in the report): B=2000 where the statistic
is cheap (calibration metrics, per-class F1 — matching the audit),
B=1000 where each replicate sorts/ranks ~17k scores (OOD AUROC/FPR95)
or re-applies a rule (ablations). All intervals are 95% percentile,
tile-level, exploratory (no patient/slide IDs exist).
"""
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "trust_engine_v3"))

from statistical_evaluation import load as LD  # noqa: E402
from statistical_evaluation import metrics as M  # noqa: E402
from statistical_evaluation import calibration as CAL  # noqa: E402
from statistical_evaluation import ood as OOD  # noqa: E402
from statistical_evaluation import ablation as ABL  # noqa: E402
from statistical_evaluation import figures as FIG  # noqa: E402
import trust_engine_v3.thresholds as T  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
FIGURES = RESULTS / "figures"
LEVEL = 0.95

# Fixed seeds, one per analysis (recorded in the output JSON).
SEED_CALIB_BOOT = {"val": 100, "crcval": 101}
SEED_OOD_BOOT = 10
SEED_LOCO_BOOT = 20
SEED_ABL_BOOT = {"val": 30, "crcval": 31}
SEED_F1_BOOT = {"val": 40, "crcval": 41}
B_CALIB = 2000
B_OOD = 1000
B_ABL = 1000
B_F1 = 2000

RANK_METHODS = ("conf", "entropy", "margin", "mi", "knn", "v3_trust")
SAFER_HIGH = ("conf", "margin")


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


def _pct_ranks(values, reference):
    ref = np.sort(np.asarray(reference, dtype=np.float64))
    lo = np.searchsorted(ref, values, side="left")
    hi = np.searchsorted(ref, values, side="right")
    return (lo + 0.5 * (hi - lo)) / len(ref)


def _v3_trust_score(signals, ref_signals):
    """Rank-average V3 trust score, #4/audit definition (higher = riskier)."""
    ranks = []
    for s in ("conf", "entropy", "margin", "mi", "knn", "maha", "energy"):
        r = _pct_ranks(signals[s], ref_signals[s])
        if s in SAFER_HIGH:
            r = 1.0 - r
        ranks.append(r)
    return np.mean(ranks, axis=0)


def _safety_for(name, signals, ref_signals):
    if name == "v3_trust":
        return -_v3_trust_score(signals, ref_signals)
    if name in ("conf", "margin"):
        return np.asarray(signals[name], dtype=np.float64)
    return -np.asarray(signals[name], dtype=np.float64)


def _boot_calibration(P, y, pred_logit, n_reps, seed):
    """Bootstrap ECE/NLL/Brier for one fixed probability mapping."""
    rng = np.random.default_rng(seed)
    n = len(y)
    p_true = P[np.arange(n), y]
    conf = P.max(axis=1)
    correct = pred_logit == y
    edges = np.linspace(0, 1, 16)
    bidx = np.clip(np.digitize(conf, edges[1:-1]), 0, 14)
    ece_d, nll_d, brier_d = [], [], []
    for _ in range(n_reps):
        idx = rng.integers(0, n, n)
        pt = p_true[idx]
        nll_d.append(float(-np.log(np.clip(pt, 1e-15, 1.0)).mean()))
        brier_d.append(float(((P[idx] ** 2).sum(axis=1) - 2 * pt + 1).mean()))
        bi = bidx[idx]
        cb = correct[idx]
        cf = conf[idx]
        cnt = np.bincount(bi, minlength=15).astype(float)
        accb = np.bincount(bi, weights=cb.astype(float), minlength=15) / np.maximum(cnt, 1)
        cfb = np.bincount(bi, weights=cf, minlength=15) / np.maximum(cnt, 1)
        ece_d.append(float((cnt / n * np.abs(accb - cfb)).sum()))
    return {"ece": M.percentile_ci(ece_d, LEVEL),
            "nll": M.percentile_ci(nll_d, LEVEL),
            "brier": M.percentile_ci(brier_d, LEVEL)}


def _boot_f1(y, pred, n_reps, seed):
    """Bootstrap per-class F1 (and recall) CIs from full-split resamples."""
    rng = np.random.default_rng(seed)
    n = len(y)
    reps = {c: [] for c in range(9)}
    reps_rec = {c: [] for c in range(9)}
    for _ in range(n_reps):
        idx = rng.integers(0, n, n)
        prf = M.per_class_prf(y[idx], pred[idx])
        for c in range(9):
            reps[c].append(prf[c]["f1"])
            reps_rec[c].append(prf[c]["recall"])
    return {M.CLASSES[c]: {
        "f1": M.percentile_ci(reps[c], LEVEL),
        "recall": M.percentile_ci(reps_rec[c], LEVEL)} for c in range(9)}


def main():
    t_start = time.time()
    timings = {}
    out = {"meta": {
        "level": LEVEL, "unit": "tile (image-level, exploratory)",
        "clustering_respected": False,
        "val_caveat": ("Val metrics are optimistic (#1: same-slide tiles "
                       "almost certainly mix across train/val/calib; only "
                       "CRC-VAL is a clean generalisation estimate)."),
        "crcval_role": "frozen reporting only; no threshold fitted on it, "
                       "no method selected on it.",
        "ensemble_rule_note": ("Headline accuracy/F1/pred/decisions use "
            "prob-averaging (stored pred); conf/entropy/margin/NLL/Brier/"
            "ECE/reliability/calibration use logit-averaging (softmax of "
            "temperature-divided mean logits). See audit METHOD.md."),
        "seeds": {"calib_boot": SEED_CALIB_BOOT, "ood_boot": SEED_OOD_BOOT,
                  "loco_boot": SEED_LOCO_BOOT, "abl_boot": SEED_ABL_BOOT,
                  "f1_boot": SEED_F1_BOOT,
                  "paired_isotonic_boot": "calib_boot seed + 1000"},
        "n_reps": {"calib": B_CALIB, "ood": B_OOD, "ablation": B_ABL,
                   "per_class_f1": B_F1},
    }}
    logits = LD.load_logits()
    signals = LD.load_signals()
    decide = LD.load_decide()
    analysis = LD.load_analysis()
    T_ens = signals["T_ens"]
    y = {s: logits[s]["y"] for s in LD.SPLITS}
    pred = {s: signals[s]["pred"] for s in LD.SPLITS}  # prob-averaging
    probs_cal, probs_raw, pred_logit = {}, {}, {}
    for s in LD.SPLITS:
        probs_cal[s] = LD.ensemble_probs(logits[s]["L"], temperature=T_ens)
        probs_raw[s] = LD.ensemble_probs(logits[s]["L"], temperature=1.0)
        pred_logit[s] = probs_cal[s].argmax(axis=1)  # logit-averaging
    out["meta"]["temperature_ens"] = T_ens
    out["meta"]["n"] = {s: int(len(y[s])) for s in LD.SPLITS}
    # logit- vs prob-averaging disagreement (audit finding, restated)
    out["ensemble_rule_sensitivity"] = {
        s: {"n_disagree": int((pred_logit[s] != pred[s]).sum()),
            "acc_prob_avg": float((pred[s] == y[s]).mean()),
            "acc_logit_avg": float((pred_logit[s] == y[s]).mean())}
        for s in LD.SPLITS}

    # ---- 1. Reliability diagrams -------------------------------------
    t0 = time.time()
    out["reliability_diagrams"] = {}
    for s in ("val", "crcval"):
        path = FIGURES / f"reliability_{s}.png"
        bins = FIG.plot_reliability_diagram(
            probs_cal[s], probs_raw[s], y[s], pred_logit[s], path,
            f"Reliability diagram — {s} (n={len(y[s])}, logit-averaging rule)")
        ece_c, _ = M.ece(probs_cal[s], y[s], pred_logit[s], n_bins=15)
        ece_r, _ = M.ece(probs_raw[s], y[s], pred_logit[s], n_bins=15)
        out["reliability_diagrams"][s] = {
            "figure": str(path.relative_to(ROOT)),
            "ece_calibrated": ece_c, "ece_raw": ece_r,
            "bins_calibrated": bins["calibrated"], "bins_raw": bins["raw"]}
    timings["reliability_diagrams"] = round(time.time() - t0, 1)

    # ---- 2. Calibration comparison -----------------------------------
    t0 = time.time()
    correct_calib = pred_logit["calib"] == y["calib"]
    iso = CAL.fit_isotonic(probs_cal["calib"], correct_calib)
    out["calibration_comparison"] = {"method": {
        "raw": "softmax(mean logits, T=1.0)",
        "temperature": f"softmax(mean logits, T={T_ens:.4f}), fitted on calib in #2",
        "isotonic": ("isotonic map on the temperature-scaled max-prob, "
                     "fitted on calib only; argmax-preserving "
                     "redistribution of the remaining mass")},
        "splits": {}}
    # keep raw replicate arrays for the paired isotonic-vs-temperature test
    for s in ("val", "crcval"):
        probs_iso = CAL.apply_isotonic(probs_cal[s], iso)
        # ECE for the isotonic mapping is judged on the isotonic vector's
        # OWN argmax (the map can flip predictions when it returns ~0;
        # see calibration.py). NLL/Brier are argmax-independent.
        pred_iso = probs_iso.argmax(axis=1)
        n_flips = int((pred_iso != pred_logit[s]).sum())
        entry = {"n_argmax_changed_vs_logit_avg": n_flips}
        for name, P, pr in (("raw", probs_raw[s], pred_logit[s]),
                            ("temperature", probs_cal[s], pred_logit[s]),
                            ("isotonic", probs_iso, pred_iso)):
            ece_v, _ = M.ece(P, y[s], pr, n_bins=15)
            entry[name] = {
                "ece": ece_v, "nll": M.nll(P, y[s]),
                "brier": M.brier_score(P, y[s]),
                "accuracy": float((pr == y[s]).mean()),
                "bootstrap_ci": _boot_calibration(
                    P, y[s], pr, B_CALIB, SEED_CALIB_BOOT[s])}
        # paired bootstrap CIs: isotonic minus temperature (same resamples;
        # seed = calib-boot seed + 1000, recorded in meta)
        rng = np.random.default_rng(SEED_CALIB_BOOT[s] + 1000)
        n = len(y[s])
        diffs = {"ece": [], "nll": [], "brier": []}
        Pc, Pi = probs_cal[s], probs_iso
        pt_c = Pc[np.arange(n), y[s]]
        pt_i = Pi[np.arange(n), y[s]]
        conf_c, conf_i = Pc.max(axis=1), Pi.max(axis=1)
        cor_c = pred_logit[s] == y[s]   # temperature side: logit-avg argmax
        cor_i = pred_iso == y[s]        # isotonic side: its own argmax
        edges = np.linspace(0, 1, 16)
        bc = np.clip(np.digitize(conf_c, edges[1:-1]), 0, 14)
        bi = np.clip(np.digitize(conf_i, edges[1:-1]), 0, 14)

        def _ece_rep(bidx, cf, cb, idx):
            b = bidx[idx]
            cnt = np.bincount(b, minlength=15).astype(float)
            accb = np.bincount(b, weights=cb[idx].astype(float),
                               minlength=15) / np.maximum(cnt, 1)
            cfb = np.bincount(b, weights=cf[idx], minlength=15) / np.maximum(cnt, 1)
            return float((cnt / n * np.abs(accb - cfb)).sum())

        for _ in range(B_CALIB):
            idx = rng.integers(0, n, n)
            diffs["ece"].append(_ece_rep(bi, conf_i, cor_i, idx)
                                - _ece_rep(bc, conf_c, cor_c, idx))
            diffs["nll"].append(
                float(-np.log(np.clip(pt_i[idx], 1e-15, 1.0)).mean())
                - float(-np.log(np.clip(pt_c[idx], 1e-15, 1.0)).mean()))
            diffs["brier"].append(
                float(((Pi[idx] ** 2).sum(axis=1) - 2 * pt_i[idx] + 1).mean())
                - float(((Pc[idx] ** 2).sum(axis=1) - 2 * pt_c[idx] + 1).mean()))
        entry["paired_isotonic_minus_temperature"] = {
            k: dict(mean_diff=float(np.mean(v)),
                    se=float(np.std(v, ddof=1)),
                    lo=float(np.quantile(v, 0.025)),
                    hi=float(np.quantile(v, 0.975)), level=LEVEL,
                    includes_zero=bool(np.quantile(v, 0.025) <= 0 <= np.quantile(v, 0.975)))
            for k, v in diffs.items()}
        out["calibration_comparison"]["splits"][s] = entry
    out["calibration_comparison"]["isotonic_fit"] = {
        "n_calib": int(len(y["calib"])),
        "calib_errors": int((~correct_calib).sum()),
        "note": ("Only 5 calib errors: the isotonic map is fitted on an "
                 "almost-perfect calib set, so it has almost nothing to "
                 "learn — see report for the consequence.")}

    # store isotonic probs for reuse in stage 2 summary only (not saved)
    timings["calibration_comparison"] = round(time.time() - t0, 1)

    # ---- 3a. OOD: CRC-VAL-as-shifted ---------------------------------
    t0 = time.time()
    point = OOD.point_metrics_shifted(signals)
    out["ood_shifted"] = {"setup": "val in-dist (n=10,002) vs CRC-VAL shifted (n=7,180); stored #2 signals",
                          "point": point}
    # cross-check vs #5's detection table
    shift5 = LD.load_json(ROOT / "shift_detection" / "results" / "shift_detection.json")
    out["ood_shifted"]["cross_check_vs_5"] = {
        name: {"auroc_here": point[name]["auroc"],
               "auroc_5": shift5["detection"][name]["auroc"],
               "abs_diff": abs(point[name]["auroc"] - shift5["detection"][name]["auroc"])}
        for name in ("knn", "maha", "energy")}
    reps = OOD.bootstrap_shifted(signals, n_reps=B_OOD, seed=SEED_OOD_BOOT)
    boot = {}
    for name, r in reps.items():
        boot[name] = {"auroc_ci": M.percentile_ci(r["auroc"], LEVEL),
                      "fpr95_ci": M.percentile_ci(r["fpr95"], LEVEL)}
    # paired bootstrap CI for KNN-Maha AUROC difference (same resamples)
    boot["paired_knn_minus_maha_auroc"] = M.paired_difference_ci(
        np.asarray(reps["knn"]["auroc"]), np.asarray(reps["maha"]["auroc"]), LEVEL)
    boot["paired_knn_minus_maha_fpr95"] = M.paired_difference_ci(
        np.asarray(reps["knn"]["fpr95"]), np.asarray(reps["maha"]["fpr95"]), LEVEL)
    out["ood_shifted"]["bootstrap"] = boot
    sc = OOD.shifted_scores(signals)
    dl = M.delong_paired_auroc(sc["knn"][0], sc["knn"][1],
                               sc["maha"][0], sc["maha"][1])
    out["ood_shifted"]["delong_knn_vs_maha"] = dl
    out["ood_shifted"]["delong_knn_vs_energy"] = M.delong_paired_auroc(
        sc["knn"][0], sc["knn"][1], sc["energy"][0], sc["energy"][1])
    out["ood_shifted"]["delong_knn_vs_msp"] = M.delong_paired_auroc(
        sc["knn"][0], sc["knn"][1], sc["msp"][0], sc["msp"][1])
    timings["ood_shifted"] = round(time.time() - t0, 1)

    # ---- 3b. OOD: LOCO -----------------------------------------------
    t0 = time.time()
    from trust_engine_v3.data import load_splits, CLASSES as _CL
    splits = load_splits()
    X_train, y_train, _ = splits["train"]
    X_val, y_val, _ = splits["val"]
    del splits["crcval"], splits["calib"]
    gc.collect()
    out["ood_loco"] = {"setup": ("fit KNN(k=10, cosine, 10k subsample, seed 0) "
        "and Mahalanobis (Ledoit-Wolf, v2 impl.) on train-minus-held-class; "
        "held class TRAIN tiles as OOD vs VAL as in-dist. Energy/MSP have "
        "no LOCO column: logit-based, no train logits stored."),
        "held_classes": {}}
    # LOCO scores are cached (results/loco_scores.npz) so a rerun after a
    # later-stage failure does not redo the ~8 min Mahalanobis scoring.
    loco_cache = RESULTS / "loco_scores.npz"
    cached = {}
    if loco_cache.exists():
        z = np.load(loco_cache)
        cached = {k: z[k] for k in z.files}
    for cls_name in ("MUC", "STR"):
        k = _CL.index(cls_name)
        X_held = X_train[y_train == k]
        cache_keys = {f"{name}_{side}": f"{cls_name}_{name}_{side}"
                      for name in ("knn", "maha")
                      for side in ("in", "held")}
        if all(key in cached for key in cache_keys.values()):
            scores = {
                "knn": (cached[cache_keys["knn_in"]], cached[cache_keys["knn_held"]]),
                "maha": (cached[cache_keys["maha_in"]], cached[cache_keys["maha_held"]]),
                "n_fit": int(len(X_train) - (y_train == k).sum()),
                "n_held": int(len(X_held)),
                "n_indist": int(len(X_val)),
            }
        else:
            scores = OOD.loco_raw_scores(X_train, y_train, k, X_held, X_val)
            to_save = dict(cached)
            for name in ("knn", "maha"):
                to_save[cache_keys[f"{name}_in"]] = scores[name][0]
                to_save[cache_keys[f"{name}_held"]] = scores[name][1]
            np.savez(loco_cache, **to_save)
            cached = to_save
        pt = {name: M.detection_metrics(scores[name][0], scores[name][1])
              for name in ("knn", "maha")}
        reps_l = OOD.bootstrap_loco(
            {name: scores[name] for name in ("knn", "maha")},
            n_reps=B_OOD, seed=SEED_LOCO_BOOT)
        dl_l = M.delong_paired_auroc(scores["knn"][0], scores["knn"][1],
                                     scores["maha"][0], scores["maha"][1])
        out["ood_loco"]["held_classes"][cls_name] = {
            "n_fit": scores["n_fit"], "n_held": scores["n_held"],
            "n_indist": scores["n_indist"],
            "point": pt,
            "cross_check_vs_5": {
                name: {"auroc_here": pt[name]["auroc"],
                       "auroc_5": shift5["loco"][cls_name][name]["auroc"],
                       "abs_diff": abs(pt[name]["auroc"]
                                       - shift5["loco"][cls_name][name]["auroc"])}
                for name in ("knn", "maha")},
            "bootstrap": {
                name: {"auroc_ci": M.percentile_ci(reps_l[name]["auroc"], LEVEL),
                       "fpr95_ci": M.percentile_ci(reps_l[name]["fpr95"], LEVEL)}
                for name in ("knn", "maha")},
            "paired_knn_minus_maha_auroc": M.paired_difference_ci(
                np.asarray(reps_l["knn"]["auroc"]),
                np.asarray(reps_l["maha"]["auroc"]), LEVEL),
            "delong_knn_vs_maha": dl_l}
        del scores
        gc.collect()
    del X_train, y_train, X_val, y_val
    gc.collect()
    timings["ood_loco"] = round(time.time() - t0, 1)

    # ---- 4. Risk-coverage CIs: REUSED from the audit -----------------
    t0 = time.time()
    audit_boot = LD.load_audit("bootstrap_cis.json")
    # independent cross-check of the point AURCs from stored signals.
    # Reference: the audit's risk_coverage.json (all 6 methods incl.
    # margin, which #4's file does not contain) + #4's claimed values
    # for the 5 methods #4 reported.
    audit_rc = LD.load_audit("risk_coverage.json")
    claimed = LD.load_json(ROOT / "risk_coverage" / "results" / "risk_coverage_results.json")
    cross = {}
    for s in ("val", "crcval"):
        correct = pred[s] == y[s]
        for name in RANK_METHODS:
            sf = _safety_for(name, signals[s], signals["calib"])
            mine = M.aurc(sf, correct)
            entry = {"mine": mine,
                     "audit": audit_rc["splits"][s][name]["aurc"],
                     "abs_diff_vs_audit": abs(
                         mine - audit_rc["splits"][s][name]["aurc"])}
            if name in claimed["ens"][s]:
                entry["claimed_4"] = claimed["ens"][s][name]["aurc"]
                entry["abs_diff_vs_4"] = abs(
                    mine - claimed["ens"][s][name]["aurc"])
            cross[f"{s}.{name}"] = entry
    out["risk_coverage"] = {
        "source": ("REUSED from the audit: statistical_validation/results/"
                   "bootstrap_cis.json (B=2000, seeds val=0, crcval=1) and "
                   "verification_aurc.json. NOT recomputed here; point "
                   "AURCs cross-checked below from stored signals."),
        "aurc_ci": {s: {name: audit_boot[s]["aurc"][name]
                        for name in RANK_METHODS} for s in ("val", "crcval")},
        "aurc_rank1_frac": {s: audit_boot[s]["aurc_rank1_frac"]
                            for s in ("val", "crcval")},
        "aurc_rank_counts": {s: audit_boot[s]["aurc_rank_counts"]
                             for s in ("val", "crcval")},
        "aurc_paired_differences": {
            s: audit_boot[s]["aurc_paired_differences"]
            for s in ("val", "crcval")},
        "aurc_point_cross_check": cross,
        "v3_reliable_error_rate_clopper_pearson": {
            s: audit_boot[s]["v3_reliable_error_rate"]
            for s in ("val", "crcval")},
    }
    timings["risk_coverage_reuse"] = round(time.time() - t0, 1)

    # ---- 5. Leave-one-signal-out ablations ---------------------------
    t0 = time.time()
    variants = []
    boot_reps = {}
    for drop in [None, "conf", "entropy", "margin", "mi", "knn", "maha", "energy"]:
        res, thr, (unc, ood) = ABL.run_variant(
            T, drop, signals["calib"], y["calib"],
            signals["val"], y["val"], signals["crcval"], y["crcval"])
        variants.append(res)
        boot_reps[res["variant"]] = {}
        for split, s in (("val", "val"), ("crcval", "crcval")):
            reps_v = ABL.bootstrap_variant(
                T, thr, unc, ood, signals[s], y[s],
                n_reps=B_ABL, seed=SEED_ABL_BOOT[split])
            boot_reps[res["variant"]][split] = ABL.summarise_reps(reps_v)
        # paired review-rate difference vs full rule (same resamples):
        # recompute with a shared seed per split so draws match the full
        # rule's draws — bootstrap_variant draws depend only on seed, so
        # re-running the full variant with the same seed reproduces them.
        variants[-1]["bootstrap"] = boot_reps[res["variant"]]
    # paired diffs vs full (recompute full-rule reps with the same seeds)
    full = variants[0]
    full_thr = {k: full["thresholds"][k] for k in full["thresholds"]}
    for v in variants[1:]:
        drop = v["dropped"]
        unc, ood = ABL.variant_signal_lists(drop)
        thr_v = {k: v["thresholds"][k] for k in v["thresholds"]}
        for split, s in (("val", "val"), ("crcval", "crcval")):
            reps_full = ABL.bootstrap_variant(
                T, full_thr, ABL.UNC_FULL, ABL.OOD_FULL,
                signals[s], y[s], n_reps=B_ABL, seed=SEED_ABL_BOOT[split])
            reps_v = ABL.bootstrap_variant(
                T, thr_v, unc, ood, signals[s], y[s],
                n_reps=B_ABL, seed=SEED_ABL_BOOT[split])
            v["bootstrap"][split]["paired_vs_full_review_rate"] = \
                ABL.paired_review_diff(reps_v, reps_full)
            v["bootstrap"][split]["paired_vs_full_errors_caught_frac"] = \
                M.paired_difference_ci(
                    np.asarray(reps_v["errors_caught_frac"]),
                    np.asarray(reps_full["errors_caught_frac"]), LEVEL)
    out["ablations"] = {
        "method": ("Leave-one-signal-out; thresholds re-fit on calib per "
                   "variant under the same <=0.01 constraint (#2's "
                   "fit_thresholds); bootstrap thresholds frozen, B=1000."),
        "single_signal_diagnostics_from_2": analysis["val_single_signal"],
        "variants": variants}
    timings["ablations"] = round(time.time() - t0, 1)

    # ---- 6. Per-class CIs (STR, MUS + all classes) --------------------
    t0 = time.time()
    out["per_class_ci"] = {
        "source": ("F1/recall CIs computed here (B=2000 bootstrap on the "
                   "full split); audit bootstrap_cis.json recall/precision "
                   "CIs cited for cross-check."),
        "splits": {}}
    for s in ("val", "crcval"):
        boot_f1 = _boot_f1(y[s], pred[s], B_F1, SEED_F1_BOOT[s])
        prf = M.per_class_prf(y[s], pred[s])
        audit_pc = {c["class"]: c for c in
                    LD.load_audit("verification_metrics.json")[s]["per_class"]}
        entry = {}
        for d in prf:
            cls = d["cls"]
            entry[cls] = {
                "n": d["n"], "errors": d["errors"],
                "accuracy": d["recall"],  # per-class accuracy == recall
                "precision": d["precision"], "recall": d["recall"],
                "f1": d["f1"],
                "f1_bootstrap_ci": boot_f1[cls]["f1"],
                "recall_bootstrap_ci": boot_f1[cls]["recall"],
                "audit_recall_ci": audit_boot[s]["per_class_recall"][cls],
                "audit_precision_ci": audit_boot[s]["per_class_precision"][cls],
                "audit_f1_point": audit_pc[cls]["f1"]}
        out["per_class_ci"]["splits"][s] = entry
    timings["per_class_ci"] = round(time.time() - t0, 1)

    out["timings_seconds"] = timings
    out["meta"]["elapsed_seconds"] = round(time.time() - t_start, 1)
    RESULTS.mkdir(parents=True, exist_ok=True)
    with open(RESULTS / "statistical_evaluation_results.json", "w") as f:
        json.dump(_jsonable(out), f, indent=1)
    print(json.dumps({"elapsed_seconds": out["meta"]["elapsed_seconds"],
                      "timings": timings}, indent=1))
    print("wrote", RESULTS / "statistical_evaluation_results.json")


if __name__ == "__main__":
    main()
