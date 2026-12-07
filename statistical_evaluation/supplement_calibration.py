"""Supplement to #7: isotonic failure mechanism + paired temperature-vs-raw.

Appends two entries to statistical_evaluation_results.json:
  * calibration_comparison["isotonic_mechanism"]: the fitted isotonic
    map (grid values) and how many val/crcval samples get their
    max-probability crushed below 0.5/0.1 by it, with their NLL share.
  * calibration_comparison["paired_temperature_minus_raw"]: paired
    bootstrap CIs (B=2000, seeds 110 val / 111 crcval) for ECE/NLL/Brier,
    temperature minus raw, same resamples for both methods.

Read-only on all other artifacts; only the #7 results JSON is updated.
Run: venv/bin/python -m statistical_evaluation.supplement_calibration
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from statistical_evaluation import load as LD  # noqa: E402
from statistical_evaluation import metrics as M  # noqa: E402
from statistical_evaluation import calibration as CAL  # noqa: E402

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
B = 2000
SEEDS = {"val": 110, "crcval": 111}
LEVEL = 0.95


def main():
    logits = LD.load_logits()
    signals = LD.load_signals()
    y = {s: logits[s]["y"] for s in LD.SPLITS}
    T_ens = signals["T_ens"]
    probs_cal, probs_raw, pred_logit = {}, {}, {}
    for s in LD.SPLITS:
        probs_cal[s] = LD.ensemble_probs(logits[s]["L"], temperature=T_ens)
        probs_raw[s] = LD.ensemble_probs(logits[s]["L"], temperature=1.0)
        pred_logit[s] = probs_cal[s].argmax(axis=1)

    # --- isotonic mechanism -------------------------------------------
    correct_calib = pred_logit["calib"] == y["calib"]
    iso = CAL.fit_isotonic(probs_cal["calib"], correct_calib)
    grid = np.linspace(0, 1, 21)
    mechanism = {
        "fitted_map_grid_conf": [float(v) for v in grid],
        "fitted_map_value": [float(v) for v in iso.predict(grid)],
        "n_calib_below_conf_0.9": int((probs_cal["calib"].max(axis=1) < 0.9).sum()),
        "n_calib_below_conf_0.99": int((probs_cal["calib"].max(axis=1) < 0.99).sum()),
        "per_split": {},
    }
    for s in ("val", "crcval"):
        P_iso = CAL.apply_isotonic(probs_cal[s], iso)
        conf_new = P_iso.max(axis=1)
        conf_old = probs_cal[s].max(axis=1)
        pt_iso = P_iso[np.arange(len(y[s])), y[s]]
        pt_cal = probs_cal[s][np.arange(len(y[s])), y[s]]
        nll_iso = float(-np.log(np.clip(pt_iso, 1e-15, 1.0)).mean())
        nll_cal = float(-np.log(np.clip(pt_cal, 1e-15, 1.0)).mean())
        crushed = conf_new < 0.5
        nll_crushed = float(-np.log(np.clip(pt_iso[crushed], 1e-15, 1.0)).sum())
        mechanism["per_split"][s] = {
            "n": int(len(y[s])),
            "n_conf_new_below_0.5": int(crushed.sum()),
            "n_conf_new_below_0.1": int((conf_new < 0.1).sum()),
            "n_conf_old_below_0.5": int((conf_old < 0.5).sum()),
            "n_argmax_changed": int((P_iso.argmax(axis=1) != pred_logit[s]).sum()),
            "n_p_true_zero": int((pt_iso == 0).sum()),
            "nll_isotonic": nll_iso, "nll_temperature": nll_cal,
            "nll_total_isotonic": nll_iso * len(y[s]),
            "nll_total_from_crushed": nll_crushed,
            "frac_nll_from_crushed": nll_crushed / max(nll_iso * len(y[s]), 1e-12),
        }

    # --- paired temperature-minus-raw ----------------------------------
    paired = {}
    for s in ("val", "crcval"):
        rng = np.random.default_rng(SEEDS[s])
        n = len(y[s])
        Pc, Pr = probs_cal[s], probs_raw[s]
        pt_c = Pc[np.arange(n), y[s]]
        pt_r = Pr[np.arange(n), y[s]]
        conf_c, conf_r = Pc.max(axis=1), Pr.max(axis=1)
        cor = pred_logit[s] == y[s]
        edges = np.linspace(0, 1, 16)
        bc = np.clip(np.digitize(conf_c, edges[1:-1]), 0, 14)
        br = np.clip(np.digitize(conf_r, edges[1:-1]), 0, 14)

        def _ece_rep(bidx, cf, idx):
            b = bidx[idx]
            cnt = np.bincount(b, minlength=15).astype(float)
            accb = np.bincount(b, weights=cor[idx].astype(float),
                               minlength=15) / np.maximum(cnt, 1)
            cfb = np.bincount(b, weights=cf[idx], minlength=15) / np.maximum(cnt, 1)
            return float((cnt / n * np.abs(accb - cfb)).sum())

        diffs = {"ece": [], "nll": [], "brier": []}
        for _ in range(B):
            idx = rng.integers(0, n, n)
            diffs["ece"].append(_ece_rep(bc, conf_c, idx) - _ece_rep(br, conf_r, idx))
            diffs["nll"].append(
                float(-np.log(np.clip(pt_c[idx], 1e-15, 1.0)).mean())
                - float(-np.log(np.clip(pt_r[idx], 1e-15, 1.0)).mean()))
            diffs["brier"].append(
                float(((Pc[idx] ** 2).sum(axis=1) - 2 * pt_c[idx] + 1).mean())
                - float(((Pr[idx] ** 2).sum(axis=1) - 2 * pt_r[idx] + 1).mean()))
        paired[s] = {
            k: dict(mean_diff=float(np.mean(v)), se=float(np.std(v, ddof=1)),
                    lo=float(np.quantile(v, 0.025)),
                    hi=float(np.quantile(v, 0.975)), level=LEVEL,
                    includes_zero=bool(np.quantile(v, 0.025) <= 0 <= np.quantile(v, 0.975)),
                    n_reps=B, seed=SEEDS[s])
            for k, v in diffs.items()}

    path = RESULTS / "statistical_evaluation_results.json"
    with open(path) as f:
        out = json.load(f)
    out["calibration_comparison"]["isotonic_mechanism"] = mechanism
    out["calibration_comparison"]["paired_temperature_minus_raw"] = paired
    out["meta"]["supplement"] = {
        "script": "statistical_evaluation/supplement_calibration.py",
        "paired_temp_minus_raw": {"n_reps": B, "seeds": SEEDS},
    }
    with open(path, "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps({"isotonic_mechanism": mechanism,
                      "paired_temperature_minus_raw": paired}, indent=1))


if __name__ == "__main__":
    main()
