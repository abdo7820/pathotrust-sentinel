"""Loading for Class-Specific Error Analysis (#8).

Reads the stored REPRODUCTION artifacts read-only (logits.npz,
signals.npz, decide.json) plus the staged phikon2 embedding shards
(torch .pt, weights_only=True). No model .pkl is ever loaded.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import softmax

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "trust_engine_v3" / "results"
DATA_DIR = ROOT / "data"
CLASSES = ("ADI", "BACK", "DEB", "LYM", "MUC", "MUS", "NORM", "STR", "TUM")
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}
SPLITS = ("calib", "val", "crcval")
SIGNALS = ("conf", "entropy", "margin", "mi", "energy", "knn", "maha")


def load_logits():
    """Stored 5-seed raw logits + labels + ids per split."""
    d = np.load(RESULTS / "logits.npz")
    return {s: {"L": d[f"L_{s}"], "y": d[f"y_{s}"], "ids": d[f"ids_{s}"]}
            for s in SPLITS}


def load_signals():
    """Stored V3 signals per split (ensemble + seed-0 variants)."""
    d = np.load(RESULTS / "signals.npz")
    out = {"T_ens": float(d["T_ens"][0]), "T_s0": float(d["T_s0"][0])}
    for s in SPLITS:
        out[s] = {k: d[f"{s}_{k}"] for k in
                  ("conf", "entropy", "margin", "mi", "energy", "knn",
                   "maha", "pred", "s0_conf", "s0_entropy", "s0_margin",
                   "s0_mi", "s0_energy", "s0_knn", "s0_maha", "s0_pred")}
    return out


def load_decide():
    with open(RESULTS / "decide.json") as f:
        return json.load(f)


def ensemble_probs(member_logits, temperature=1.0):
    """Logit-averaging rule: softmax of temperature-divided mean logits.

    This is the probability rule behind conf/entropy/margin/NLL/Brier/
    ECE/conformal (audit METHOD.md). Headline accuracy/F1/pred use the
    OTHER rule (prob-averaging, stored ``pred``); keep them apart.
    """
    Lmean = np.asarray(member_logits, dtype=np.float64).mean(axis=0)
    return softmax(Lmean / temperature, axis=-1)


def prob_avg_pred(member_logits):
    """Prob-averaging rule: argmax of the mean of member softmax probs."""
    P = softmax(np.asarray(member_logits, dtype=np.float64), axis=-1)
    return P.mean(axis=0).argmax(axis=1)


def load_shards(shard_dir):
    """One shard dir -> (X float32 (N,1024), y int (N,), ids (N,)).

    Uses torch.load(weights_only=True): shards contain only tensors,
    label strings and id strings, so this is safe.
    """
    import torch

    X, y, ids = [], [], []
    for f in sorted(Path(shard_dir).glob("shard_*.pt")):
        s = torch.load(f, map_location="cpu", weights_only=True)
        X.append(np.asarray(s["embeddings"], dtype=np.float32))
        y += [CLASS_TO_IDX[c] for c in s["labels"]]
        ids += list(s["image_ids"])
    return np.concatenate(X), np.array(y, dtype=np.int64), np.array(ids)


def load_embeddings(data_dir=DATA_DIR):
    """Return dict split -> (X, y, ids) for train/val/calib/crcval.

    The 49 train shards hold the whole 100K (train+val+calib); the 4
    crcval shards hold CRC-VAL. Splits come from manifest.csv.
    """
    man = pd.read_csv(Path(data_dir) / "manifest.csv",
                      usecols=["image_id", "class", "split"])
    split_of = dict(zip(man.image_id, man.split))
    out = {}
    X100, y100, ids100 = load_shards(Path(data_dir) / "embeddings"
                                     / "phikon2" / "train")
    sp = np.array([split_of[i] for i in ids100])
    for split in ("train", "val", "calib"):
        m = sp == split
        out[split] = (X100[m], y100[m], ids100[m])
    Xc, yc, idsc = load_shards(Path(data_dir) / "embeddings" / "phikon2"
                               / "crcval")
    out["crcval"] = (Xc, yc, idsc)
    return out
