"""Evaluation of attribution maps — PathoTrust v3, improvement #6.

Reuses the v2 faithfulness machinery (``space-build/medtrust/explain.py``:
deletion/insertion curves, random-baseline AUC, faithfulness score) with
an independent implementation of the same algorithm, and adds:

* ``heatmap_pearson`` / ``topk_overlap`` — map-similarity primitives.
* ``stability_under_noise`` — attribution stability under small input
  perturbations (a map that changes completely under +/-2% noise is not
  a trustworthy explanation).
* ``baseline_stability`` — IG stability across baselines (zero vs grey
  vs channel-mean): IG is baseline-dependent by construction, so the
  spread across baselines must be reported, not hidden.
* ``sensitivity_check`` — perturbing the *least*-important pixels should
  move the prediction little; perturbing the *most*-important pixels
  should move it a lot. A map that fails this is not localising the
  decision, whatever it looks like.
* ``diagnose_saturation`` — the v2 M8 failure-mode detector: a saturated
  softmax (prob ~1.0) makes occlusion drops ~0 and faithfulness collapse
  toward random. The evaluation must *flag* this instead of reporting a
  low faithfulness number without comment.
"""
import numpy as np

_trapz = getattr(np, "trapezoid", None) or np.trapz


# ---------------------------------------------------------------------------
# Faithfulness: deletion / insertion (same algorithm as v2 explain.py)
# ---------------------------------------------------------------------------

def _curve(predict_fn, img, heat, target, mode, steps=10, block=16):
    h, w, _ = img.shape
    fill = img.mean(axis=(0, 1))
    hb = heat[:h // block * block, :w // block * block].reshape(
        h // block, block, w // block, block).mean(axis=(1, 3))
    order = np.argsort(-hb.ravel())
    n = len(order)
    imgs = []
    for s in range(steps + 1):
        k = int(n * s / steps)
        sel = order[:k]
        m = np.zeros(n, dtype=bool)
        m[sel] = True
        m = np.kron(m.reshape(h // block, w // block),
                    np.ones((block, block), dtype=bool))
        m = np.pad(m, ((0, h - m.shape[0]), (0, w - m.shape[1])))
        o = img.copy()
        if mode == "deletion":
            o[m] = fill
        else:
            o = np.where(m[..., None], img, fill).astype(img.dtype)
        imgs.append(o)
    return predict_fn(np.stack(imgs))[:, target]


def deletion_insertion(predict_fn, img, heat, target, steps=10, block=16):
    """Faithful heatmap => deletion AUC low, insertion AUC high."""
    d = _curve(predict_fn, img, heat, target, "deletion", steps, block)
    i = _curve(predict_fn, img, heat, target, "insertion", steps, block)
    return {"deletion_auc": float(_trapz(d, dx=1 / (len(d) - 1))),
            "insertion_auc": float(_trapz(i, dx=1 / (len(i) - 1)))}


def random_baseline_auc(predict_fn, img, target, seed=0, n=5, steps=10,
                        block=16):
    """Sanity check: a random heatmap should be worse than the real one."""
    rng = np.random.default_rng(seed)
    rs = [deletion_insertion(predict_fn, img, rng.random(img.shape[:2]),
                             target, steps=steps, block=block)
          for _ in range(n)]
    return {k: float(np.mean([x[k] for x in rs])) for k in rs[0]}


def faithfulness_score(res, rand):
    return ((rand["deletion_auc"] - res["deletion_auc"])
            + (res["insertion_auc"] - rand["insertion_auc"]))


def localisation_mass(heat, mask):
    """Fraction of *positive* attribution mass inside a ground-truth mask.

    Only meaningful on mocks with known ground truth (SYNTHETIC). A map
    that puts its mass on the distractor scores ~0 here.
    """
    pos = np.clip(np.asarray(heat, dtype=float), 0, None)
    total = pos.sum()
    if total <= 0:
        return 0.0
    return float(pos[mask].sum() / total)


# ---------------------------------------------------------------------------
# Stability / sensitivity
# ---------------------------------------------------------------------------

def heatmap_pearson(a, b):
    """Pearson correlation between two flattened heatmaps."""
    a = np.asarray(a, dtype=float).ravel()
    b = np.asarray(b, dtype=float).ravel()
    if a.std() == 0 or b.std() == 0:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def topk_overlap(a, b, frac=0.10):
    """Fraction of the top-``frac`` pixels shared between two heatmaps."""
    a = np.asarray(a, dtype=float).ravel()
    b = np.asarray(b, dtype=float).ravel()
    k = max(1, int(len(a) * frac))
    sa = set(np.argsort(-a)[:k].tolist())
    sb = set(np.argsort(-b)[:k].tolist())
    return float(len(sa & sb) / k)


def stability_under_noise(attr_fn, img_float, noise_sigma=0.02, n_seeds=3,
                          seed=0):
    """Attribution stability under small Gaussian input perturbations.

    ``attr_fn`` maps a float (H,W,3) image to a (H,W) heatmap. Returns the
    mean Pearson correlation and mean top-10% overlap vs the clean map.
    """
    rng = np.random.default_rng(seed)
    base = attr_fn(img_float)
    corrs, overlaps = [], []
    for _ in range(n_seeds):
        noisy = np.clip(img_float + rng.normal(0, noise_sigma,
                                               size=img_float.shape),
                        0, 1).astype(np.float32)
        m = attr_fn(noisy)
        corrs.append(heatmap_pearson(base, m))
        overlaps.append(topk_overlap(base, m))
    return {"pearson_mean": float(np.mean(corrs)),
            "pearson_min": float(np.min(corrs)),
            "topk_overlap_mean": float(np.mean(overlaps)),
            "topk_overlap_min": float(np.min(overlaps))}


def baseline_stability(model, x, target, ig_fn, baselines):
    """IG stability across baselines: pairwise Pearson between IG maps.

    ``baselines``: dict name -> baseline tensor. Returns the pairwise
    correlations and their mean/min. IG is baseline-dependent by design;
    a low mean correlation means the explanation depends strongly on an
    arbitrary baseline choice and must be reported as such.
    """
    import torch
    maps = {}
    for name, bl in baselines.items():
        _, m = ig_fn(model, x, target, baseline=bl)
        maps[name] = m
    names = list(maps)
    pairs = {}
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            pairs[f"{names[i]}_vs_{names[j]}"] = heatmap_pearson(
                maps[names[i]], maps[names[j]])
    vals = list(pairs.values())
    return {"pairwise_pearson": pairs,
            "mean": float(np.mean(vals)) if vals else 1.0,
            "min": float(np.min(vals)) if vals else 1.0}


def sensitivity_check(predict_fn, img, heat, target, frac=0.5,
                      fill="zero"):
    """Occlude the least- vs most-important pixels and compare prob drops.

    Occlusion (not additive zero-mean noise, which cancels out in a
    sum-model and cannot discriminate): the selected pixels are set to
    ``fill`` ("zero" = black, "mean" = image mean colour). Returns
    (delta_least, delta_most): |prob change| when the least-important
    ``frac`` of pixels is occluded vs the most-important ``frac``. A
    localising map should give delta_most >> delta_least.
    """
    flat = np.asarray(heat, dtype=float).ravel()
    order = np.argsort(flat)
    n = len(order)
    k = int(n * frac)
    least = np.zeros(n, dtype=bool)
    least[order[:k]] = True
    most = np.zeros(n, dtype=bool)
    most[order[-k:]] = True
    base = float(predict_fn(img[None])[0, target])
    fill_val = (np.zeros(3) if fill == "zero"
                else img.mean(axis=(0, 1)))
    out = {}
    for name, mask in (("least", least), ("most", most)):
        m2d = mask.reshape(img.shape[:2])
        o = img.copy()
        o[m2d] = fill_val
        p = float(predict_fn(o[None])[0, target])
        out[name] = abs(p - base)
    return {"delta_least": out["least"], "delta_most": out["most"],
            "ratio_most_over_least": (out["most"] / out["least"]
                                      if out["least"] > 1e-12 else float("inf"))}


# ---------------------------------------------------------------------------
# Saturation diagnosis (v2 M8 failure mode)
# ---------------------------------------------------------------------------

def diagnose_saturation(prob, faithfulness, deletion_auc,
                        random_deletion_auc, prob_thr=0.99,
                        faith_thr=0.10):
    """Flag the saturation failure mode.

    A saturated softmax (prob >= ``prob_thr``) leaves occlusion with
    nothing to drop: deletion AUC ~ random and faithfulness ~ 0. That is
    a *measurement* failure, not evidence that the model looks nowhere.
    Returns a dict with boolean flags and a plain-language verdict.
    """
    saturated = bool(prob >= prob_thr)
    collapsed = bool(faithfulness < faith_thr)
    gap = float(random_deletion_auc - deletion_auc)
    if saturated and collapsed:
        verdict = ("SATURATED: prob ~1.0 and faithfulness collapsed toward "
                   "random — occlusion cannot measure attribution here; "
                   "use IG (gradient-based, not prob-drop-based) or "
                   "lower the decision threshold for the explanation.")
    elif collapsed:
        verdict = ("FAITHFULNESS COLLAPSED but not saturated: the map does "
                   "not localise the decision (or the model is insensitive "
                   "to occlusion); do not trust this heatmap.")
    elif saturated:
        verdict = ("Saturated prob but faithfulness held: occlusion still "
                   "measured a drop; treat the number cautiously.")
    else:
        verdict = "OK: no saturation failure detected."
    return {"saturated": saturated, "faithfulness_collapsed": collapsed,
            "prob": float(prob), "faithfulness": float(faithfulness),
            "deletion_minus_random_gap": gap, "verdict": verdict}
