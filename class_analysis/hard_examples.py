"""Hard-example mining (#8.3).

Lists the hardest examples on val and CRC-VAL by several orderings
(lowest margin / highest entropy / highest KNN among errors, and
highest-confidence errors), with image_id, true/predicted class and all
7 signals, and checks whether the V3 rule catches them (recomputed from
the stored signals + #2 thresholds -- thresholds are NOT refit).
"""
import numpy as np

from .load import CLASSES, SIGNALS


def v3_flags(signals, thr):
    """Per-sample trigger counts (n_unc, n_ood) under the #2 V3 rule.

    conf/margin trigger BELOW threshold, all others ABOVE. Categories
    follow trust_engine_v3/thresholds.py decide(): Reliable (no trigger),
    Uncertain (n_ood==0, n_unc==1), OOD (n_ood>=1, n_unc<2),
    Human Review Required (n_unc>=2).
    """
    n = len(signals["conf"])
    n_unc = np.zeros(n, dtype=int)
    for s in ("conf", "entropy", "margin", "mi"):
        if s in ("conf", "margin"):
            n_unc += (signals[s] < thr[s]).astype(int)
        else:
            n_unc += (signals[s] > thr[s]).astype(int)
    n_ood = np.zeros(n, dtype=int)
    for s in ("knn", "maha", "energy"):
        n_ood += (signals[s] > thr[s]).astype(int)
    cats = np.full(n, "Reliable Prediction", dtype=object)
    cats[(n_ood == 0) & (n_unc == 1)] = "Uncertain Prediction"
    cats[(n_ood >= 1) & (n_unc < 2)] = "OOD Detection"
    cats[n_unc >= 2] = "Human Review Required"
    return cats, n_unc, n_ood


def _row(i, y, pred, ids, signals, cats, n_unc, n_ood):
    return {
        "image_id": str(ids[i]),
        "true": CLASSES[int(y[i])],
        "pred": CLASSES[int(pred[i])],
        "v3_category": str(cats[i]),
        "v3_caught": bool(cats[i] != "Reliable Prediction"),
        "n_unc": int(n_unc[i]),
        "n_ood": int(n_ood[i]),
        **{s: float(signals[s][i]) for s in SIGNALS},
    }


def hardest_examples(y, pred, ids, signals, thr, top_k=10):
    """Hard-example lists. Each ordering is computed over errors only,
    except 'highest_conf_error' which is also over errors (the most
    dangerous kind: confidently wrong).

    Returns dict ordering -> list of rows (top_k each), plus a summary
    of class clustering (counts of true classes among the union of the
    hardest errors) and the V3 catch rate per ordering.
    """
    y = np.asarray(y)
    pred = np.asarray(pred)
    cats, n_unc, n_ood = v3_flags(signals, thr)
    err_idx = np.where(y != pred)[0]
    out = {"n_errors": int(len(err_idx)), "lists": {}, "summary": {}}
    if len(err_idx) == 0:
        return out

    def take(order_idx, key):
        sel = order_idx[:top_k]
        rows = [_row(i, y, pred, ids, signals, cats, n_unc, n_ood)
                for i in sel]
        out["lists"][key] = rows
        out["summary"][key] = {
            "n": len(rows),
            "v3_caught": int(sum(r["v3_caught"] for r in rows)),
            "true_class_counts": {
                c: int(sum(1 for r in rows if r["true"] == c))
                for c in CLASSES if any(r["true"] == c for r in rows)},
        }

    take(err_idx[np.argsort(signals["margin"][err_idx])], "lowest_margin")
    take(err_idx[np.argsort(-signals["entropy"][err_idx])],
         "highest_entropy")
    take(err_idx[np.argsort(-signals["knn"][err_idx])], "highest_knn")
    take(err_idx[np.argsort(-signals["conf"][err_idx])],
         "highest_conf_error")
    take(err_idx[np.argsort(-signals["mi"][err_idx])], "highest_mi")
    # Union of the hardest lists: does the class distribution cluster?
    union = set()
    for rows in out["lists"].values():
        union.update(r["image_id"] for r in rows)
    out["summary"]["union_n"] = len(union)
    return out
