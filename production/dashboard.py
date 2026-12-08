"""PathoTrust v3 production dashboard (improvement #10).

EMBEDDING-MODE DEMO -- run with:
  venv/bin/streamlit run production/dashboard.py   (from workspace/medtrust-v3)

Input is a 1024-d Phikon-v2 embedding: pick a staged val sample or
upload a .npy / .npz / .json embedding. Image upload is NOT offered:
no raw histology images and no backbone exist on this VM (BLOCKED,
specified in the report -- not faked with a dummy backbone).

Panels: single-sample trust breakdown, conformal set, running rates
(from the JSONL prediction log), class-distribution monitor, drift
panel (fitted #5 thresholds + a live check on one real val batch and
one real CRC-VAL batch), latency panel.
"""
import io
import json
import sys
from pathlib import Path

PROD_DIR = Path(__file__).resolve().parent
ROOT = PROD_DIR.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import streamlit as st


@st.cache_resource(show_spinner="Loading v3 production artifact ...")
def _cached_service():
    from production.service import ProductionService
    return ProductionService()


def _load_service():
    return _cached_service()


def _embedding_from_upload(uploaded):
    name = uploaded.name.lower()
    raw = uploaded.read()
    if name.endswith(".npy"):
        return np.load(io.BytesIO(raw)).astype(np.float64)
    if name.endswith(".npz"):
        d = np.load(io.BytesIO(raw))
        key = "embedding" if "embedding" in d else ("embeddings" if "embeddings" in d else None)
        if key is None:
            raise ValueError("npz must contain 'embedding' or 'embeddings'")
        arr = np.asarray(d[key], dtype=np.float64)
        return arr[0] if arr.ndim == 2 else arr
    if name.endswith(".json"):
        obj = json.loads(raw.decode())
        arr = np.asarray(obj["embedding"] if isinstance(obj, dict) else obj,
                         dtype=np.float64)
        return arr[0] if arr.ndim == 2 else arr
    raise ValueError("upload .npy, .npz or .json (1024-d embedding)")


def main():
    import streamlit as st
    from production.monitoring import rollup
    from production.samples import load_samples

    st.set_page_config(page_title="PathoTrust v3 — Production",
                       layout="wide")
    st.title("PathoTrust v3 — Production & Monitoring")
    st.warning(
        "**Embedding-mode demo.** Input is a 1024-d Phikon-v2 embedding. "
        "Image upload is blocked on this VM: no raw tiles and no backbone "
        "are available here. The image path is specified in the #10 report "
        "for Colab/GPU or the HF Space.")
    svc = _load_service()
    cfg = svc.config
    man = cfg.manifest

    with st.sidebar:
        st.header("Model")
        st.write(f"**{svc.model_id}**")
        st.write(f"NN search: `{svc.nn_mode}` (k=10)")
        st.write(f"Temperature: `{svc.temperature:.4f}`")
        st.write(f"Conformal: randomised APS α={cfg.conformal['alpha']}, "
                 f"qhat={cfg.conformal['qhat']:.4f}")
        st.write(f"Artifact load: `{svc.load_seconds:.1f}s`")
        st.caption("Val-based numbers are optimistic (#1: slide "
                   "disjointness unproven). CRC-VAL is the clean estimate.")

    # ------------------------------------------------ single-sample report
    st.header("Single-sample trust report")
    samples = load_samples()
    labels = [f"{iid} — true {svc.classes[int(y)]} / pred "
              f"{svc.classes[int(p)]} / {d}"
              for iid, y, p, d in zip(samples["image_ids"], samples["y"],
                                      samples["pred"], samples["decisions"])]
    col_a, col_b = st.columns([2, 1])
    with col_a:
        choice = st.selectbox("Staged val sample", labels)
        uploaded = st.file_uploader("…or upload an embedding "
                                    "(.npy / .npz / .json, 1024-d)",
                                    type=["npy", "npz", "json"])
    emb, image_id, true_label = None, None, None
    if uploaded is not None:
        try:
            emb = _embedding_from_upload(uploaded)
            image_id = f"upload:{uploaded.name}"
        except Exception as exc:  # noqa: BLE001
            st.error(f"Could not read embedding: {exc}")
    if emb is None:
        i = labels.index(choice)
        emb = samples["embeddings"][i].astype(np.float64)
        image_id = samples["image_ids"][i]
        true_label = svc.classes[int(samples["y"][i])]
    if st.button("Run trust report", type="primary"):
        try:
            rep = svc.predict_one(emb, image_id=image_id)
        except Exception as exc:  # noqa: BLE001
            st.error(f"Prediction failed: {exc}")
            return
        st.subheader(f"Prediction: **{rep['predicted_class']}**  "
                     f"(confidence {rep['calibrated_confidence']:.4f})")
        if true_label is not None:
            st.write(f"True label: **{true_label}** — "
                     f"{'correct' if rep['predicted_class'] == true_label else 'ERROR'}")
        decision = rep["decision"]
        colour = {"Reliable Prediction": "green",
                  "Uncertain Prediction": "orange",
                  "OOD Detection": "red",
                  "Human Review Required": "red"}.get(decision, "gray")
        st.markdown(f"Decision: **:{colour}[{decision}]**  •  "
                    f"Human review: **{rep['human_review']}**")
        st.write("Conformal set (randomised APS, α="
                 f"{rep['conformal']['alpha']}): "
                 f"**{rep['conformal']['set']}** "
                 f"(size {rep['conformal']['size']})")
        rows = []
        for s in ("conf", "entropy", "margin", "mi", "knn", "maha", "energy"):
            direction = ">" if s in ("entropy", "mi", "knn", "maha", "energy") else "<"
            rows.append(dict(signal=s, value=rep["signals"][s],
                             threshold=rep["signal_thresholds"][s],
                             flags=f"{direction} thr"
                             if rep["signal_flags"][s] else "—"))
        st.dataframe(rows, use_container_width=True)
        st.write("Top-3 probabilities: " +
                 ", ".join(f"{c} {p:.4f}" for c, p in
                           sorted(rep["probabilities"].items(),
                                  key=lambda kv: -kv[1])[:3]))
        st.write("Latency (ms): " +
                 ", ".join(f"{k} {v:.2f}" for k, v in
                           rep["latency_ms"].items()
                           if k.endswith("_ms")))
        for note in rep["notes"]:
            st.info(note)

    # ------------------------------------------------------------ monitoring
    st.header("Monitoring (from the JSONL prediction log)")
    agg = rollup(cfg.log_path, svc.classes)
    snap = agg.snapshot()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Predictions logged", snap["n_predictions"])
    c2.metric("Human-review rate",
              f"{snap['human_review_rate']:.1%}" if snap["n_predictions"] else "—")
    c3.metric("Accepted (Reliable) rate",
              f"{snap['accepted_prediction_rate']:.1%}" if snap["n_predictions"] else "—")
    p95 = snap["latency_ms"]["p95"]
    c4.metric("Latency p95 (ms)",
              f"{p95:.1f}" if p95 is not None else "—")
    st.write("Per-decision counts:", snap["per_decision_counts"])
    st.write("Predicted class histogram:", snap["class_histogram"])
    st.write("Conformal size counts:", snap["conformal_size_counts"])
    if snap["drift_flagged_rate"] is not None:
        st.write(f"Per-sample drift-flagged rate: "
                 f"{snap['drift_flagged_rate']:.1%} "
                 f"(n={snap['drift_flagged_known']})")

    # class-distribution monitor: TV of the last 256 logged predictions
    st.subheader("Class-distribution monitor")
    from production.monitoring import PredictionLog
    rows = PredictionLog(cfg.log_path).read_all()
    cd = cfg.class_distribution_monitor
    st.write(f"Metric: total-variation distance of the predicted-class "
             f"histogram vs the train label baseline. "
             f"Alert threshold (val p99, B=256): **{cd['threshold']:.4f}**.")
    st.write(f"Frozen validation (from the manifest): val FAR "
             f"{man['class_distribution_monitor']['val_alert_rate']:.3f}, "
             f"CRC-VAL alert rate "
             f"{man['class_distribution_monitor']['crcval_alert_rate']:.3f}.")
    if len(rows) >= 256:
        last = rows[-256:]
        counts = np.zeros(9)
        for r in last:
            counts[r["predicted_class_idx"]] += 1
        tv = 0.5 * float(np.abs(counts / 256 - svc.class_baseline).sum())
        st.metric("TV of last 256 logged predictions", f"{tv:.4f}",
                  delta=f"threshold {cd['threshold']:.4f}",
                  delta_color="inverse")
        st.bar_chart({c: int(counts[j]) for j, c in enumerate(svc.classes)})
    else:
        st.info(f"Only {len(rows)} predictions logged — need 256 for a "
                f"full batch. Baseline (train labels): " +
                ", ".join(f"{c} {v:.3f}" for c, v in
                          zip(svc.classes, svc.class_baseline)))

    # ------------------------------------------------------------ drift panel
    st.subheader("Drift panel (#5 batch monitor)")
    dm = cfg.drift_monitor
    st.write("Alert rule: ≥2 batch metrics above their 99th-pct "
             "calib-batch null, OR frac_flagged ≥ 0.20. "
             f"Frozen validation: 28/28 CRC-VAL batches alert, "
             f"1/39 val batches (2.6% FAR).")
    st.json({k: round(v, 4) for k, v in dm["batch_thr"].items()})
    if st.button("Run live drift check (1 real val batch + 1 real CRC-VAL batch)"):
        from trust_engine_v3.data import load_splits
        from shift_detection.monitoring import partition_batches
        with st.spinner("Loading staged embeddings and scoring batches ..."):
            try:
                splits = load_splits()
            except Exception as exc:  # noqa: BLE001
                st.error("This check needs the full embedding dataset, which "
                         f"is not part of this deployment: {exc}")
                return
            vb = partition_batches(splits["val"][0], 256, seed=1)[0]
            cb = partition_batches(splits["crcval"][0], 256, seed=2)[0]
            rv, rc = svc.drift_batch(vb), svc.drift_batch(cb)
        for name, res in (("VAL batch", rv), ("CRC-VAL batch", rc)):
            st.write(f"**{name}**: alert={res['alert']}, "
                     f"fired={res['fired']}")
            st.json({k: round(v, 4) for k, v in res["metrics"].items()})

    # ------------------------------------------------------------ latency
    st.subheader("Latency")
    st.write("Single-sample latency is dominated by the exact matmul KNN "
             "(#9: ~20 ms of a ~7 ms fused report at batch level; see the "
             "report for the breakdown). Running p50/p95 above come from "
             "the log. NN mode is pinned in the config; HNSW (ef=128) is "
             "an opt-in with 2/1,000 measured CRC-VAL decision flips.")


if __name__ == "__main__":
    main()
