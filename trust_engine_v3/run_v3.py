"""End-to-end runner for Trust Engine V3 (improvement #2).

Stages (each checkpointed under trust_engine_v3/results/ so an
interrupted run resumes without refitting the expensive heads):
  1. heads     -- train 5 REPRODUCTION MLP seeds on train; save member
                  logits for calib/val/crcval + per-head val reports.
  2. signals   -- temperature (calib only), KNN + Mahalanobis (train
                  only; Mahalanobis on a stratified 40k subsample --
                  40 samples/dim is ample for a 1024-dim covariance and
                  halves peak memory), all 7 signals per split.
  3. decide    -- fit thresholds on CALIB under the risk constraint
                  (accepted-set error <= 0.01), pick the operating point,
                  evaluate on VAL, v2-rule comparison on VAL (same
                  reproduction seed-0 head, frozen v2 thresholds),
                  ablation at matched risk (same calib constraint).
  4. crcval    -- ONE frozen evaluation on CRC-VAL, reporting only.
                  Never run before stage 3 is frozen; never re-run to tune.

Usage: venv/bin/python -m trust_engine_v3.run_v3 [--stage N] [--skip-crcval]
Run from workspace/medtrust-v3/ (the venv python adds the cwd to sys.path).
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy.special import softmax

from trust_engine_v3 import heads as H
from trust_engine_v3 import signals as S
from trust_engine_v3 import thresholds as T
from trust_engine_v3.data import load_splits
from trust_engine_v3.engine import TrustEngineV3

RESULTS = Path(__file__).resolve().parent / "results"
RESULTS.mkdir(exist_ok=True)

V2_THR = dict(conf_thr=0.5594, unc_thr=8.16e-05, ood_thr=0.2301)
# Frozen v2 head numbers (from the v2 record, for the report only):
V2_FROZEN = dict(val_acc=0.9988, val_errors=12, val_review_rate=0.0935,
                 crcval_acc=0.9447, crcval_macro_f1=0.924,
                 crcval_review_rate=0.5401, crcval_errors_caught_frac=1.0,
                 crcval_reliable_error=0.0)

ABLATION_VARIANTS = [
    ("v2 signals (conf+entropy+KNN)", ("conf", "entropy"), ("knn",)),
    ("+ margin", ("conf", "entropy", "margin"), ("knn",)),
    ("+ Mahalanobis", ("conf", "entropy", "margin"), ("knn", "maha")),
    ("+ energy", ("conf", "entropy", "margin"), ("knn", "maha", "energy")),
    ("full V3 (+ ensemble MI)", ("conf", "entropy", "margin", "mi"),
     ("knn", "maha", "energy")),
]


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------- stage 1
def stage_heads(splits):
    f = RESULTS / "logits.npz"
    if f.exists():
        log("stage 1: logits.npz exists, skipping retrain")
        return dict(np.load(f)), None
    Xtr, ytr, _ = splits["train"]
    t0 = time.time()
    members = H.train_ensemble(Xtr, ytr)
    fit_s = time.time() - t0
    log(f"stage 1: 5 seeds fitted in {fit_s:.0f}s")
    out = {"fit_seconds": np.array([fit_s])}
    for split in ("calib", "val", "crcval"):
        X, y, ids = splits[split]
        L = H.member_logits(members, X)
        out[f"L_{split}"] = L
        out[f"y_{split}"] = y
        out[f"ids_{split}"] = ids
    # per-head val report (seed 0 is the primary reproduction head)
    Xv, yv, _ = splits["val"]
    out["head_report_val"] = np.array([json.dumps(H.head_report(members, Xv, yv))])
    np.savez_compressed(f, **out)
    log(f"stage 1: val head report {out['head_report_val'][0]}")
    return dict(np.load(f)), members


# ---------------------------------------------------------------- stage 2
def stage_signals(splits, logits):
    f = RESULTS / "signals.npz"
    if f.exists():
        log("stage 2: signals.npz exists, skipping")
        return dict(np.load(f, allow_pickle=True)), None, None
    Xtr, ytr, _ = splits["train"]
    yca = logits["y_calib"]
    # temperature on ensemble-mean logits, calib only
    cal_ens = S.fit_temperature(logits["L_calib"], yca)
    # temperature on seed-0 logits, calib only (for the v2-rule comparison)
    cal_s0 = S.fit_temperature(logits["L_calib"][0:1], yca)
    log(f"stage 2: temperature ensemble={cal_ens.T:.4f} seed0={cal_s0.T:.4f}")
    # OOD detectors on train only: KNN on the full train matrix;
    # Mahalanobis on a stratified 36k subsample (4k/class) -- 36 samples
    # per dim is ample for a 1024-dim covariance and halves peak memory
    # (a full float64 fit needs ~1.3 GB of transient copies).
    from medtrust import ood as _ood
    rng = np.random.default_rng(0)
    idx = np.concatenate([rng.choice(np.where(ytr == k)[0], size=4000, replace=False)
                          for k in range(9)])
    det = dict(knn=_ood.KNN(k=10).fit(Xtr),
               maha=_ood.Mahalanobis().fit(Xtr[idx].astype(np.float64), ytr[idx]))
    log("stage 2: KNN(k=10) on full train; Mahalanobis on stratified 36k subsample")
    out = {"T_ens": np.array([cal_ens.T]), "T_s0": np.array([cal_s0.T])}
    for split in ("calib", "val", "crcval"):
        X, y, _ = splits[split]
        sig = S.ensemble_logits_to_signals(logits[f"L_{split}"], calibrator=cal_ens)
        ood = S.ood_scores(det, X)  # computed once, shared by ensemble + seed-0
        sig.update(ood)
        sig["pred"] = softmax(logits[f"L_{split}"], -1).mean(0).argmax(1)
        # single-head (seed 0) signals for the v2-rule comparison
        s0 = S.ensemble_logits_to_signals(logits[f"L_{split}"][0:1], calibrator=cal_s0)
        s0.update(ood)
        s0["pred"] = logits[f"L_{split}"][0].argmax(1)
        for k, v in sig.items():
            out[f"{split}_{k}"] = v
        for k, v in s0.items():
            out[f"{split}_s0_{k}"] = v
    np.savez_compressed(f, **out)
    log("stage 2: signals saved")
    return dict(np.load(f, allow_pickle=True)), cal_ens, det


def _sig(d, split, prefix=""):
    keys = ("conf", "entropy", "margin", "mi", "knn", "maha", "energy", "pred")
    return {k: d[f"{split}_{prefix}{k}"] for k in keys}


# ---------------------------------------------------------------- stage 3
def stage_decide(logits, sig, members=None, cal_ens=None, det=None, val_split=None):
    yca, yva = logits["y_calib"], logits["y_val"]
    sig_ca, sig_va = _sig(sig, "calib"), _sig(sig, "val")
    thr, fit_rep = T.fit_thresholds(sig_ca, yca, sig_ca["pred"])
    cats_va, _, _ = T.decide(sig_va, thr)
    ev_val = T.evaluate(cats_va, yva, sig_va["pred"])
    # v2 rule on the REPRODUCTION seed-0 head, frozen v2 thresholds
    s0_va = _sig(sig, "val", prefix="s0_")
    rel_v2 = T.v2_rule(s0_va, **V2_THR)
    ev_v2 = dict(review_rate=float((~rel_v2).mean()),
                 errors_caught=int(((s0_va["pred"] != yva) & ~rel_v2).sum()),
                 errors=int((s0_va["pred"] != yva).sum()),
                 reliable_error=float(((s0_va["pred"] != yva) & rel_v2).sum()
                                      / max(rel_v2.sum(), 1)),
                 reliable_n=int(rel_v2.sum()))
    # ablation at MATCHED RISK: every variant's thresholds re-fit on calib
    # under the same constraint (accepted-set error <= 0.01); compare on val.
    ablation = []
    for name, unc, ood in ABLATION_VARIANTS:
        thr_a, rep_a = T.fit_thresholds(sig_ca, yca, sig_ca["pred"],
                                        unc_signals=unc, ood_signals=ood)
        cats_a, _, _ = T.decide(sig_va, thr_a, unc, ood)
        ev_a = T.evaluate(cats_a, yva, sig_va["pred"])
        ablation.append(dict(variant=name, chosen_q=rep_a["chosen_q"],
                             calib_review_rate=rep_a["calib_review_rate"],
                             calib_reliable_error=rep_a["calib_reliable_error"],
                             val_review_rate=ev_a["review_rate"],
                             val_errors_caught=ev_a["errors_caught"],
                             val_errors=ev_a["errors"],
                             val_reliable_error=ev_a["reliable_error"],
                             val_category_counts=ev_a["category_counts"]))
    res = dict(thresholds={k: float(v) for k, v in thr.items()},
               fit_report=fit_rep, val=ev_val, v2_rule_reproduction=ev_v2,
               ablation=ablation, v2_frozen=V2_FROZEN)
    (RESULTS / "decide.json").write_text(json.dumps(res, indent=2))
    log(f"stage 3: val review={ev_val['review_rate']:.4f} "
        f"caught={ev_val['errors_caught']}/{ev_val['errors']} "
        f"reliable_err={ev_val['reliable_error']:.4f}")
    log(f"stage 3: v2-rule(repro) review={ev_v2['review_rate']:.4f} "
        f"caught={ev_v2['errors_caught']}/{ev_v2['errors']} "
        f"reliable_err={ev_v2['reliable_error']:.4f}")
    # Engine smoke test (only on a fresh run, when members/det are in memory):
    # build the real TrustEngineV3 and report on 3 val embeddings.
    if members is not None and cal_ens is not None and det is not None:
        from trust_engine_v3.engine import TrustEngineV3
        eng = TrustEngineV3(members, cal_ens, det, thr)
        Xv, yv2, idsv = val_split
        t0 = time.time()
        reps = [eng.report(Xv[i], image_id=str(idsv[i])) for i in range(3)]
        dt = (time.time() - t0) / 3
        log(f"stage 3: engine smoke test ok, {dt:.2f}s/report; "
            f"statuses={[r['status'] for r in reps]}")
        res["engine_smoke_test"] = dict(seconds_per_report=dt,
                                        statuses=[r["status"] for r in reps],
                                        example_report=reps[0])
        (RESULTS / "decide.json").write_text(json.dumps(res, indent=2))
    return res


# ---------------------------------------------------------------- stage 4
def stage_crcval(logits, sig, res):
    f = RESULTS / "crcval.json"
    if f.exists():
        log("stage 4: crcval.json exists, skipping (frozen, run once)")
        return json.loads(f.read_text())
    thr = {k: float(v) for k, v in res["thresholds"].items()}
    ycv = logits["y_crcval"]
    sig_cv = _sig(sig, "crcval")
    cats, _, _ = T.decide(sig_cv, thr)
    ev = T.evaluate(cats, ycv, sig_cv["pred"])
    # v2 rule on reproduction seed-0 head, for the same frozen comparison
    s0_cv = _sig(sig, "crcval", prefix="s0_")
    rel_v2 = T.v2_rule(s0_cv, **V2_THR)
    ev_v2 = dict(review_rate=float((~rel_v2).mean()),
                 errors_caught=int(((s0_cv["pred"] != ycv) & ~rel_v2).sum()),
                 errors=int((s0_cv["pred"] != ycv).sum()),
                 reliable_error=float(((s0_cv["pred"] != ycv) & rel_v2).sum()
                                      / max(rel_v2.sum(), 1)))
    out = dict(frozen_thresholds=thr, v3=ev, v2_rule_reproduction=ev_v2,
               note="FROZEN evaluation for reporting only. Thresholds were "
                    "fitted on CALIB and the operating point chosen on VAL; "
                    "no selection or tuning used CRC-VAL.")
    f.write_text(json.dumps(out, indent=2))
    log(f"stage 4 (CRC-VAL, frozen): acc={ev['accuracy']:.4f} "
        f"review={ev['review_rate']:.4f} caught={ev['errors_caught']}/{ev['errors']} "
        f"reliable_err={ev['reliable_error']:.4f}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", type=int, default=4, help="run stages up to N")
    ap.add_argument("--skip-crcval", action="store_true")
    args = ap.parse_args()
    t0 = time.time()
    splits = load_splits()
    log(f"data loaded: " + ", ".join(f"{k}={v[0].shape[0]}" for k, v in splits.items()))
    logits, members = stage_heads(splits)
    if args.stage < 2:
        return
    sig, cal_ens, det = stage_signals(splits, logits)
    if args.stage < 3:
        return
    res = stage_decide(logits, sig, members, cal_ens, det, splits["val"])
    if args.stage < 4 or args.skip_crcval:
        log(f"done through stage 3 in {(time.time()-t0)/60:.1f} min")
        return
    stage_crcval(logits, sig, res)
    log(f"all stages done in {(time.time()-t0)/60:.1f} min")


if __name__ == "__main__":
    main()
