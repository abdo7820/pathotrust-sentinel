"""Runner for Class-Specific Error Analysis (#8).

Reads stored REPRODUCTION artifacts + staged phikon2 embeddings only.
Writes results/class_analysis_results.json and figures/*.png.
CRC-VAL is frozen reporting only; no threshold is fitted on it.
"""
import json
import time
from pathlib import Path

import numpy as np

from class_analysis import confusion as cf
from class_analysis import embeddings as emb
from class_analysis import hard_examples as he
from class_analysis import uncertainty as unc
from class_analysis.load import (CLASSES, SIGNALS, ensemble_probs,
                                 load_decide, load_embeddings, load_logits,
                                 load_signals, prob_avg_pred)

HERE = Path(__file__).resolve().parent
RESULTS_DIR = HERE / "results"
FIGURES_DIR = HERE / "figures"


def _jsonable(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(f"not jsonable: {type(o)}")


def main():
    t0 = time.time()
    RESULTS_DIR.mkdir(exist_ok=True)
    FIGURES_DIR.mkdir(exist_ok=True)
    out = {"meta": {
        "step": "8 Class-Specific Error Analysis",
        "date": "2026-12-07",
        "val_caveat": ("Val metrics are optimistic (#1: image-level split "
                       "almost certainly mixes same-slide tiles across "
                       "train/val/calib; only CRC-VAL is a clean "
                       "generalisation estimate)."),
        "crcval_role": "frozen reporting only; no threshold fitted on it, "
                       "no method selected on it.",
        "predictions": "ensemble prob-averaging (stored pred)",
        "calibration_probs": ("logit-averaging, softmax(mean logits / "
                              "T_ens=1.3098)"),
    }}

    print("[1/8] loading logits + signals ...", flush=True)
    L = load_logits()
    S = load_signals()
    decide = load_decide()
    thr = decide["thresholds"]
    out["meta"]["T_ens"] = S["T_ens"]
    out["meta"]["v3_thresholds"] = {k: float(v) for k, v in thr.items()}

    # Sanity: stored pred must match prob-averaging recomputation.
    for s in ("val", "crcval"):
        recomputed = prob_avg_pred(L[s]["L"])
        mismatch = int((recomputed != S[s]["pred"]).sum())
        out["meta"][f"pred_recompute_mismatch_{s}"] = mismatch
        print(f"    {s}: stored-vs-recomputed pred mismatch = {mismatch}",
              flush=True)

    print("[2/8] confusion matrices + ranked pairs ...", flush=True)
    out["confusion"] = {}
    for s in ("val", "crcval"):
        y, pred = L[s]["y"], S[s]["pred"]
        cm = cf.confusion_matrix(y, pred)
        pairs = cf.ranked_pairs(cm)
        out["confusion"][s] = {
            "n": int(len(y)),
            "errors": int((y != pred).sum()),
            "accuracy": float((y == pred).mean()),
            "matrix": cm.tolist(),
            "per_class": cf.per_class_stats(cm),
            "ranked_pairs": pairs,
            "error_flag_fractions_all": cf.error_flag_fractions(
                y, pred, S[s], thr),
        }
        for c in ("STR", "MUS", "DEB", "ADI"):
            ci = CLASSES.index(c)
            out["confusion"][s][f"error_flag_fractions_{c}"] = \
                cf.error_flag_fractions(y, pred, S[s], thr, true_cls=ci)

    print("[3/8] signal profiles of top confused pairs ...", flush=True)
    out["pair_profiles"] = {}
    for s in ("val", "crcval"):
        y, pred = L[s]["y"], S[s]["pred"]
        profs = {}
        for p in out["confusion"][s]["ranked_pairs"][:8]:
            t, pr = CLASSES.index(p["true"]), CLASSES.index(p["pred"])
            prof = cf.pair_signal_profile(y, pred, S[s], t, pr)
            prof["flag_fractions"] = cf.error_flag_fractions(
                y, pred, S[s], thr, true_cls=t)
            # flag fractions restricted to THIS pair: recompute on pair mask
            mask = (y == t) & (pred == pr)
            any_flag = np.zeros(int(mask.sum()), dtype=bool)
            pair_flags = {}
            for sig in SIGNALS:
                flag = (S[s][sig][mask] < thr[sig] if sig in ("conf", "margin")
                        else S[s][sig][mask] > thr[sig])
                pair_flags[f"flag_{sig}"] = float(flag.mean())
                any_flag |= flag
            pair_flags["flag_any_v3"] = float(any_flag.mean())
            prof["pair_flag_fractions"] = pair_flags
            profs[f"{p['true']}->{p['pred']}"] = prof
        out["pair_profiles"][s] = profs

    print("[4/8] per-class uncertainty + calibration ...", flush=True)
    out["uncertainty"] = {}
    out["calibration"] = {}
    for s in ("val", "crcval"):
        y, pred = L[s]["y"], S[s]["pred"]
        out["uncertainty"][s] = unc.per_class_signal_stats(y, pred, S[s])
        probs = ensemble_probs(L[s]["L"], temperature=S["T_ens"])
        cal = unc.per_class_calibration(probs, y, pred)
        cal["global_ece"] = unc.ece(probs, y, pred)
        cal["reliability_bins"] = unc.reliability_bins(probs, y, pred)
        out["calibration"][s] = cal

    print("[5/8] hard examples ...", flush=True)
    out["hard_examples"] = {}
    for s in ("val", "crcval"):
        out["hard_examples"][s] = he.hardest_examples(
            L[s]["y"], S[s]["pred"], L[s]["ids"], S[s], thr, top_k=10)

    print("[6/8] loading embeddings (train/val/crcval) ...", flush=True)
    E = load_embeddings()
    Xtr, ytr, _ = E["train"]
    Xva, yva, _ = E["val"]
    Xcv, ycv, _ = E["crcval"]
    out["meta"]["embedding_n"] = {"train": int(len(ytr)),
                                  "val": int(len(yva)),
                                  "crcval": int(len(ycv))}
    print(f"    train={len(ytr)} val={len(yva)} crcval={len(ycv)}",
          flush=True)

    print("[7/8] centroids + nearest-centroid diagnostic ...", flush=True)
    cents_tr = emb.class_centroids(Xtr, ytr)
    cents_cv = emb.class_centroids(Xcv, ycv)
    cents_va = emb.class_centroids(Xva, yva)
    d_tr = emb.centroid_distance_matrix(cents_tr)
    out["centroids"] = {
        "train_centroid_distances": d_tr.tolist(),
        "nearest_classes_train": emb.nearest_centroid_classes(d_tr),
        "drift_train_to_crcval": {
            c: float(np.linalg.norm(
                emb.l2_normalize(cents_cv[i:i + 1])[0]
                - emb.l2_normalize(cents_tr[i:i + 1])[0]))
            for i, c in enumerate(CLASSES)},
        "drift_train_to_val": {
            c: float(np.linalg.norm(
                emb.l2_normalize(cents_va[i:i + 1])[0]
                - emb.l2_normalize(cents_tr[i:i + 1])[0]))
            for i, c in enumerate(CLASSES)},
    }
    # Nearest-train-centroid classifier on CRC-VAL / val (embedding-space
    # separability diagnostic, no head involved).
    for name, X, y in (("crcval", Xcv, ycv), ("val", Xva, yva)):
        Xn = emb.l2_normalize(X)
        Cn = emb.l2_normalize(cents_tr)
        d = np.sqrt(np.maximum(2.0 - 2.0 * (Xn @ Cn.T), 0.0))
        nc_pred = d.argmin(axis=1)
        per = {}
        for i, c in enumerate(CLASSES):
            m = y == i
            per[c] = {"n": int(m.sum()),
                      "nearest_centroid_acc": float((nc_pred[m] == i).mean())}
        out["centroids"][f"nearest_centroid_crcval_{name}"] = {
            "overall_acc": float((nc_pred == y).mean()), "per_class": per}
        # for STR/MUS: where do their samples' nearest centroids point?
        for ci, c in ((7, "STR"), (5, "MUS")):
            m = y == ci
            vals, counts = np.unique(nc_pred[m], return_counts=True)
            out["centroids"][f"nearest_centroid_crcval_{name}"][f"{c}_nn_dist"] = {
                CLASSES[v]: int(k) for v, k in zip(vals, counts)}

    print("[8/8] PCA + t-SNE + figures ...", flush=True)
    figs = _figures(Xtr, ytr, Xcv, ycv, Xva, yva, L, S, out)
    out["figures"] = figs
    out["meta"]["elapsed_seconds"] = round(time.time() - t0, 1)
    out["meta"]["compute"] = ("VM ~1.5 shared CPUs, ~6 GB RAM, no GPU; "
                              "PCA fit on 20k stratified train subsample; "
                              "t-SNE on n=2000 CRC-VAL subsample (all 380 "
                              "errors + all STR/MUS + stratified rest); "
                              "sklearn 1.9.1; umap-learn NOT installed "
                              "(not attempted -- t-SNE ran in reasonable "
                              "time).")
    with open(RESULTS_DIR / "class_analysis_results.json", "w") as f:
        json.dump(out, f, indent=1, default=_jsonable)
    print(f"DONE in {time.time() - t0:.0f}s -> "
          f"{RESULTS_DIR / 'class_analysis_results.json'}", flush=True)
    return out


def _figures(Xtr, ytr, Xcv, ycv, Xva, yva, L, S, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rng = np.random.default_rng(8)
    paths = {}

    # --- PCA: fit on 20k stratified train subsample, project CRC-VAL ---
    idx_fit = []
    for i in range(9):
        pool = np.where(ytr == i)[0]
        k = min(len(pool), 20000 // 9)
        idx_fit.append(rng.choice(pool, size=k, replace=False))
    idx_fit = np.concatenate(idx_fit)
    coords_cv, evr = emb.pca_project(Xtr[idx_fit], Xcv, n_components=2)
    coords_va, _ = emb.pca_project(Xtr[idx_fit], Xva, n_components=2)
    out["pca"] = {"explained_variance_ratio": evr,
                  "fit_n": int(len(idx_fit))}
    print(f"    PCA EVR: {evr}", flush=True)

    cmap = plt.get_cmap("tab10")
    colors = {c: cmap(i) for i, c in enumerate(CLASSES)}

    # Fig 1: CRC-VAL PCA by true class, STR/MUS emphasised
    fig, ax = plt.subplots(figsize=(9, 7))
    for i, c in enumerate(CLASSES):
        m = ycv == i
        lw = 2.2 if c in ("STR", "MUS") else 0.7
        ms = 26 if c in ("STR", "MUS") else 9
        ax.scatter(coords_cv[m, 0], coords_cv[m, 1], s=ms, c=[colors[c]],
                   label=c, alpha=0.75 if c in ("STR", "MUS") else 0.45,
                   linewidths=lw, edgecolors="white")
    ax.set_title("CRC-VAL embeddings, PCA (fit on train) -- true class\n"
                 "STR / MUS emphasised; overlap = texture confusion zone")
    ax.set_xlabel(f"PC1 ({evr[0]:.1%} var)")
    ax.set_ylabel(f"PC2 ({evr[1]:.1%} var)")
    ax.legend(ncol=3, fontsize=9, markerscale=1.6)
    fig.tight_layout()
    p = FIGURES_DIR / "pca_crcval_by_class.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    paths["pca_crcval_by_class"] = str(p)

    # Fig 2: CRC-VAL PCA, correct vs error; STR/MUS errors in black edge
    fig, ax = plt.subplots(figsize=(9, 7))
    pred_cv = S["crcval"]["pred"]
    correct = ycv == pred_cv
    ax.scatter(coords_cv[correct, 0], coords_cv[correct, 1], s=6, c="0.75",
               alpha=0.35, label="correct")
    err = ~correct
    for i, c in enumerate(CLASSES):
        m = err & (ycv == i)
        if not m.sum():
            continue
        ax.scatter(coords_cv[m, 0], coords_cv[m, 1], s=30, c=[colors[c]],
                   label=f"error true {c} (n={int(m.sum())})",
                   edgecolors="black", linewidths=0.5)
    ax.set_title("CRC-VAL embeddings, PCA -- errors vs correct\n"
                 "errors sit inside / at the edge of other classes' clouds")
    ax.set_xlabel(f"PC1 ({evr[0]:.1%} var)")
    ax.set_ylabel(f"PC2 ({evr[1]:.1%} var)")
    ax.legend(fontsize=8, markerscale=1.4)
    fig.tight_layout()
    p = FIGURES_DIR / "pca_crcval_errors.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    paths["pca_crcval_errors"] = str(p)

    # --- t-SNE on justified CRC-VAL subsample ---
    sub = emb.stratified_subsample_idx(ycv, pred_cv, 2000, rng,
                                       include_all_errors=True,
                                       include_classes=(7, 5))
    print(f"    t-SNE subsample n={len(sub)} "
          f"(errors={int((ycv[sub] != pred_cv[sub]).sum())}, "
          f"STR={int((ycv[sub] == 7).sum())}, "
          f"MUS={int((ycv[sub] == 5).sum())})", flush=True)
    t_tsne = time.time()
    ts = emb.tsne_project(Xcv[sub], perplexity=30, random_state=0,
                          n_iter=1000)
    print(f"    t-SNE took {time.time() - t_tsne:.0f}s", flush=True)
    out["tsne"] = {"n": int(len(sub)), "perplexity": 30,
                   "subsample": ("all 380 CRC-VAL errors + all STR (421) + "
                                 "all MUS + stratified rest to n=2000")}
    np.savez(RESULTS_DIR / "tsne_crcval_subsample.npz",
             idx=sub, coords=ts, y=ycv[sub], pred=pred_cv[sub])
    fig, ax = plt.subplots(figsize=(9, 7))
    for i, c in enumerate(CLASSES):
        m = ycv[sub] == i
        ax.scatter(ts[m, 0], ts[m, 1], s=14 if c in ("STR", "MUS") else 7,
                   c=[colors[c]], label=c,
                   alpha=0.8 if c in ("STR", "MUS") else 0.5)
    ax.set_title("CRC-VAL embeddings, t-SNE (n=2000 subsample) -- true class")
    ax.set_xlabel("t-SNE 1")
    ax.set_ylabel("t-SNE 2")
    ax.legend(ncol=3, fontsize=9)
    fig.tight_layout()
    p = FIGURES_DIR / "tsne_crcval_by_class.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    paths["tsne_crcval_by_class"] = str(p)

    fig, ax = plt.subplots(figsize=(9, 7))
    err_sub = ycv[sub] != pred_cv[sub]
    ax.scatter(ts[~err_sub, 0], ts[~err_sub, 1], s=6, c="0.75", alpha=0.35,
               label="correct")
    for i, c in enumerate(CLASSES):
        m = err_sub & (ycv[sub] == i)
        if not m.sum():
            continue
        ax.scatter(ts[m, 0], ts[m, 1], s=28, c=[colors[c]],
                   label=f"error true {c} (n={int(m.sum())})",
                   edgecolors="black", linewidths=0.5)
    ax.set_title("CRC-VAL embeddings, t-SNE (n=2000) -- errors vs correct")
    ax.set_xlabel("t-SNE 1")
    ax.set_ylabel("t-SNE 2")
    ax.legend(fontsize=8)
    fig.tight_layout()
    p = FIGURES_DIR / "tsne_crcval_errors.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    paths["tsne_crcval_errors"] = str(p)

    # Fig 3: train centroid distance heatmap
    d = np.array(out["centroids"]["train_centroid_distances"])
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(d, cmap="viridis_r", vmin=0, vmax=2)
    ax.set_xticks(range(9))
    ax.set_yticks(range(9))
    ax.set_xticklabels(CLASSES)
    ax.set_yticklabels(CLASSES)
    ax.set_title("Train class-centroid distances (L2-normalised embeddings)")
    for i in range(9):
        for j in range(9):
            ax.text(j, i, f"{d[i, j]:.2f}", ha="center", va="center",
                    fontsize=8, color="white" if d[i, j] < 1.0 else "black")
    fig.colorbar(im, ax=ax, label="Euclidean distance")
    fig.tight_layout()
    p = FIGURES_DIR / "centroid_distances_train.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    paths["centroid_distances_train"] = str(p)

    # Fig 4: per-class signed calibration gap, val vs CRC-VAL
    fig, ax = plt.subplots(figsize=(10, 5))
    xs = np.arange(9)
    w = 0.38
    gv = [out["calibration"]["val"]["by_predicted"][c]["signed_gap"]
          for c in CLASSES]
    gc = [out["calibration"]["crcval"]["by_predicted"][c]["signed_gap"]
          for c in CLASSES]
    ax.bar(xs - w / 2, gv, w, label="val (optimistic)")
    ax.bar(xs + w / 2, gc, w, label="CRC-VAL")
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks(xs)
    ax.set_xticklabels(CLASSES)
    ax.set_ylabel("mean confidence - accuracy  (>0 = overconfident)")
    ax.set_title("Per-class signed calibration gap (predicted class)")
    ax.legend()
    fig.tight_layout()
    p = FIGURES_DIR / "calibration_gap_by_class.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    paths["calibration_gap_by_class"] = str(p)

    # Fig 5: median entropy correct vs error per class, CRC-VAL
    fig, ax = plt.subplots(figsize=(10, 5))
    ec = [out["uncertainty"]["crcval"][c]["signals"]["entropy"]["correct"]["median"]
          for c in CLASSES]
    ee = [out["uncertainty"]["crcval"][c]["signals"]["entropy"]["error"]["median"]
          if out["uncertainty"]["crcval"][c]["signals"]["entropy"]["error"]
          else np.nan for c in CLASSES]
    ax.bar(xs - w / 2, ec, w, label="correct (median entropy)")
    ax.bar(xs + w / 2, ee, w, label="error (median entropy)")
    ax.set_xticks(xs)
    ax.set_xticklabels(CLASSES)
    ax.set_ylabel("median entropy")
    ax.set_title("CRC-VAL: median entropy, correct vs error, per true class")
    ax.legend()
    fig.tight_layout()
    p = FIGURES_DIR / "entropy_correct_vs_error_crcval.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    paths["entropy_correct_vs_error_crcval"] = str(p)

    return paths


if __name__ == "__main__":
    main()
