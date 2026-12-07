"""Data loading for Trust Engine V3.

Loads the staged phikon2 embedding shards (torch .pt, weights_only=True)
and joins them to manifest.csv to recover the train/val/calib/crcval
splits. Nothing here touches Drive; shards are read locally.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

CLASSES = ["ADI", "BACK", "DEB", "LYM", "MUC", "MUS", "NORM", "STR", "TUM"]
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def load_manifest(data_dir=DATA_DIR):
    """manifest.csv -> DataFrame with columns image_id, class, split."""
    return pd.read_csv(Path(data_dir) / "manifest.csv",
                       usecols=["image_id", "class", "split"])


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


def load_splits(data_dir=DATA_DIR):
    """Return dict split -> (X, y, ids) for train/val/calib/crcval.

    The 49 train shards hold the whole 100K (train+val+calib); the 4
    crcval shards hold CRC-VAL. Splits come from manifest.csv.
    """
    man = load_manifest(data_dir)
    split_of = dict(zip(man.image_id, man.split))
    out = {}
    X100, y100, ids100 = load_shards(Path(data_dir) / "embeddings" / "phikon2" / "train")
    sp = np.array([split_of[i] for i in ids100])
    for split in ("train", "val", "calib"):
        m = sp == split
        out[split] = (X100[m], y100[m], ids100[m])
    Xc, yc, idsc = load_shards(Path(data_dir) / "embeddings" / "phikon2" / "crcval")
    out["crcval"] = (Xc, yc, idsc)
    return out
