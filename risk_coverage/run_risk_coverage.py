"""Run improvement #4 end to end (risk-coverage optimization).

Inputs (read-only, already staged by #2 -- no retraining, no .pkl loads):
  trust_engine_v3/results/logits.npz   REPRODUCTION 5-seed MLP logits
  trust_engine_v3/results/signals.npz  7 V3 signals per split (ensemble + seed-0)
  trust_engine_v3/results/decide.json  frozen V3 operating point (val)
  trust_engine_v3/results/crcval.json  frozen V3 operating point (CRC-VAL)

Protocol:
  * Five ranking scores: conf, entropy, MI, KNN, V3 combined trust score
    (rank-average of the 7 signals, ranks against CALIB; seed-0 version
    averages 6 signals -- MI is identically 0 for a single head).
  * All metrics computed on VAL (primary). CRC-VAL: ONE frozen evaluation
    for reporting only, never tuned or selected on.
  * Operating points placed on the curves: V3 (val review 3.35%,
    CRC-VAL review 40.17%) and frozen v2 (val review 9.35%, CRC-VAL
    review 54.01%), plus the v2-rule reproduction on this ensemble.
  * Threshold transfer: the val risk-0% threshold applied to CRC-VAL.

Output: risk_coverage/results/risk_coverage_results.json,
        risk_coverage/results/curves.npz,
        risk_coverage/results/figures/*.png
Run:  venv/bin/python -m risk_coverage.run_risk_coverage
"""
import json
import time
from pathlib import Path

import numpy as np

from risk_coverage.risk_coverage import (
    aurc,
    coverage_at_risk,
    evaluate_scores,
    oracle_aurc,
    per_class_curve,
    risk_at_coverage,
    risk_coverage_curve,
    score_safety,
    threshold_transfer,
)

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = Path(__file__).resolve().parent / "results"
CLASSES = ["ADI", "BACK", "DEB", "LYM", "MUC", "MUS", "NORM", "STR", "TUM"]
SCORE_NAMES = ("conf", "entropy", "mi", "knn", "v3_trust")
# Operating points (coverage, risk) from #2's frozen results.
OP_VAL_V3 = dict(coverage=9667 / 10002, review=0.0335, label="V3 val")
OP_VAL_V2_FROZEN = dict(coverage=1 - 0.0935, review=0.0935, label="frozen v2 val")
OP_VAL_V2_RULE = dict(coverage=8014 / 10002, review=0.1988,
                      label="v2 rule on reproduction ensemble (val)")
OP_CRC_V3 = dict(coverage=4296 / 7180, review=0.4017, label="V3 CRC-VAL")
OP_CRC_V2_FROZEN = dict(coverage=1 - 0.5401, review=0.5401,
                        label="frozen v2 CRC-VAL")


def load_data():
    """Signals + labels for calib/val/crcval, ensemble and seed-0."""
    d = np.load(ROOT / "trust_engine_v3" / "results" / "signals.npz")
    lg = np.load(ROOT / "trust_engine_v3" / "results" / "logits.npz")
    for split, n in (("calib", 10004), ("val", 10002), ("crcval", 7180)):
        assert lg[f"y_{split}"].shape == (n,), split
        for prefix in ("", "s0_"):
            assert d[f"{split}_{prefix}pred"].shape == (n,), (split, prefix)
    out = {}
    for split in ("calib", "val", "crcval"):
        y = lg[f"y_{split}"]
        for head, prefix in (("ens", ""), ("s0", "s0_")):
            sig = {s: d[f"{split}_{prefix}{s}"] for s in
                   ("conf", "entropy", "margin", "mi", "knn", "maha", "energy")}
            pred = d[f"{split}_{prefix}pred"]
            out[(split, head)] = dict(signals=sig, y=y, pred=pred,
                                      correct=pred == y)
    return out


def build_scores(data):
    """{head: {split: {score_name: safety array}}}."""
    out = {}
    for head, exclude in (("ens", ()), ("s0", ("mi",))):
        ref = data[("calib", head)]["signals"]
        out[head] = {}
        for split in ("val", "crcval"):
            sig = data[(split, head)]["signals"]
            scores = {}
            for name in SCORE_NAMES:
                if head == "s0" and name == "mi":
                    continue  # MI identically 0 for a single head: no ranking
                scores[name] = score_safety(sig, ref, name, exclude=exclude)
            out[head][split] = scores
    return out


def review_to_catch_all(safety, correct):
    """Review rate needed to catch every error with this ranking.

    Let p = rank (safest-first, 1-based) of the least-safe error. Reviewing
    everything from rank p down catches all errors: (N - p + 1) / N.
    """
    curve = risk_coverage_curve(safety, correct)
    n = len(correct)
    n_err = int((~correct).sum())
    k_all = int(np.where(curve["errors"] == n_err)[0][0]) + 1
    return dict(review_rate=float((n - k_all + 1) / n),
                last_error_rank=int(k_all),
                coverage_before_last=float((k_all - 1) / n))


def operating_point_risks(scores, correct, ops):
    """Risk of each score at the coverage of each operating point."""
    out = {}
    for op in ops:
        cov = op["coverage"]
        out[op["label"]] = {
            name: risk_at_coverage(s, correct, cov)
            for name, s in scores.items()
        }
    return out


def main():
    t0 = time.time()
    data = load_data()
    scores = build_scores(data)
    results = {"definitions": {
        "aurc": "AURC = (1/N) * sum_{k=1..N} e_k/k, e_k = errors among the k "
                "safest samples (exact, evaluated at every k).",
        "oracle_aurc": "AURC of the optimal ranking (all correct first, "
                       "errors last) for the same error count.",
        "excess_aurc": "AURC - oracle AURC; 0 = perfect ranking.",
        "coverage_at_risk": "Largest coverage with selective risk <= target.",
        "risk_at_coverage": "Selective risk at k = round(coverage*N) "
                            "safest samples.",
        "v3_trust": "Mean of the 7 signals' risk percentile ranks against "
                    "CALIB (conf/margin inverted); seed-0 averages 6 "
                    "(MI identically 0 for a single head).",
        "val_caveat": "Val metrics are optimistic (#1: same-slide tiles "
                      "almost certainly mixed across train/val/calib; "
                      "only CRC-VAL is a clean generalisation estimate).",
    }}
    curves_out = {}

    for head in ("ens", "s0"):
        results[head] = {}
        for split in ("val", "crcval"):
            correct = data[(split, head)]["correct"]
            sc = scores[head][split]
            ev = evaluate_scores(sc, correct)
            for name in ev:
                ev[name]["review_to_catch_all"] = review_to_catch_all(
                    sc[name], correct)
            results[head][split] = ev
            curves_out[f"{head}_{split}"] = {
                name: risk_coverage_curve(s, correct)
                for name, s in sc.items()
            }

        # Operating points on the val curves.
        val_correct = data[("val", head)]["correct"]
        results[head]["operating_points_val"] = operating_point_risks(
            scores[head]["val"], val_correct,
            [OP_VAL_V3, OP_VAL_V2_FROZEN, OP_VAL_V2_RULE])
        # Operating points on the CRC-VAL curves.
        crc_correct = data[("crcval", head)]["correct"]
        results[head]["operating_points_crcval"] = operating_point_risks(
            scores[head]["crcval"], crc_correct,
            [OP_CRC_V3, OP_CRC_V2_FROZEN])

        # Threshold transfer: val risk-0% threshold -> CRC-VAL.
        results[head]["threshold_transfer_risk0"] = {
            name: threshold_transfer(scores[head]["val"][name], val_correct,
                                     scores[head]["crcval"][name], crc_correct,
                                     target_risk=0.0)
            for name in scores[head]["val"]
        }

    # Per-class selective risk (STR, MUS) on CRC-VAL, ensemble only,
    # for the best val-AURC score + conf as reference.
    val_ev = results["ens"]["val"]
    best = min(val_ev, key=lambda n: val_ev[n]["aurc"])
    results["per_class_crcval"] = {"best_val_score": best}
    y_crc = data[("crcval", "ens")]["y"]
    correct_crc = data[("crcval", "ens")]["correct"]
    for cls_name in ("STR", "MUS"):
        ci = CLASSES.index(cls_name)
        entry = {}
        for name in (best, "conf"):
            s = scores["ens"]["crcval"][name]
            curve = per_class_curve(s, correct_crc, y_crc, ci)
            entry[name] = dict(
                n=int(curve["n"]),
                errors=int(curve["errors_total"]),
                base_error_rate=float(curve["errors_total"] / curve["n"]),
                aurc=float(curve["risk"].mean()),
                oracle_aurc=oracle_aurc(int(curve["errors_total"]),
                                        int(curve["n"])),
                risk_at_coverage={
                    c: risk_at_coverage(s[ y_crc == ci],
                                        correct_crc[y_crc == ci], float(c))
                    for c in ("0.90", "0.95", "0.99")
                })
        results["per_class_crcval"][cls_name] = entry

    # Headline numbers.
    results["headline"] = {
        "best_val_aurc_score": best,
        "val_ranking": sorted(val_ev, key=lambda n: val_ev[n]["aurc"]),
        "crcval_ranking": sorted(
            results["ens"]["crcval"],
            key=lambda n: results["ens"]["crcval"][n]["aurc"]),
        "val_errors_ens": int((~data[("val", "ens")]["correct"]).sum()),
        "val_errors_s0": int((~data[("val", "s0")]["correct"]).sum()),
        "crcval_errors_ens": int((~data[("crcval", "ens")]["correct"]).sum()),
        "crcval_errors_s0": int((~data[("crcval", "s0")]["correct"]).sum()),
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "risk_coverage_results.json").write_text(
        json.dumps(results, indent=2))
    np.savez_compressed(
        RESULTS_DIR / "curves.npz",
        **{f"{k}_{name}_{field}": curve[field]
           for k, curves in curves_out.items()
           for name, curve in curves.items()
           for field in ("coverage", "risk", "errors")})
    _plot_curves(curves_out)
    print(f"done in {time.time() - t0:.1f}s")
    print("best val AURC (ens):", best, val_ev[best]["aurc"])
    print("val ranking:", results["headline"]["val_ranking"])
    print("crcval ranking:", results["headline"]["crcval_ranking"])


def _plot_curves(curves_out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig_dir = RESULTS_DIR / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    for head, split, xlim, title in (
            ("ens", "val", (0.80, 1.0),
             "Val risk-coverage (ensemble, 10 errors)"),
            ("ens", "crcval", (0.0, 1.0),
             "CRC-VAL risk-coverage (ensemble, 380 errors)"),
            ("s0", "val", (0.80, 1.0),
             "Val risk-coverage (seed-0 single head, 16 errors)"),
            ("s0", "crcval", (0.0, 1.0),
             "CRC-VAL risk-coverage (seed-0 single head, 611 errors)")):
        curves = curves_out[f"{head}_{split}"]
        fig, ax = plt.subplots(figsize=(8, 5))
        for name, curve in curves.items():
            ax.plot(curve["coverage"], curve["risk"], label=name, lw=1.5)
        # Operating points: vertical lines at their coverage, risk 0.
        ops = ([OP_VAL_V3, OP_VAL_V2_FROZEN] if split == "val"
               else [OP_CRC_V3, OP_CRC_V2_FROZEN])
        for op in ops:
            ax.axvline(op["coverage"], ls="--", lw=1, color="grey")
            ax.text(op["coverage"], ax.get_ylim()[1] * 0.92, op["label"],
                    rotation=90, va="top", ha="right", fontsize=8)
        ax.set_xlim(*xlim)
        ax.set_ylim(bottom=0)
        ax.set_xlabel("Coverage (fraction accepted, safest first)")
        ax.set_ylabel("Selective risk (errors / accepted)")
        ax.set_title(title + "\nval-optimism caveat (#1) applies to val")
        ax.legend(fontsize=9)
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(fig_dir / f"risk_coverage_{head}_{split}.png", dpi=150)
        plt.close(fig)


if __name__ == "__main__":
    main()
