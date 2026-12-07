"""Staged demo samples for the v3 production dashboard / smoke tests.

samples_val.npz (written by build_artifact.py): all 10 val errors +
up to 8 samples per V3 decision category (seed 7), with the #10
reproduction decisions (= #2 stored decisions when the build's
equivalence check shows 0 flips).
"""
from pathlib import Path

import numpy as np

SAMPLES_PATH = Path(__file__).resolve().parent / "artifacts" / "samples_val.npz"


def load_samples(path=SAMPLES_PATH):
    d = np.load(path, allow_pickle=True)
    return dict(embeddings=np.asarray(d["embeddings"], dtype=np.float32),
                image_ids=[str(i) for i in d["image_ids"]],
                y=np.asarray(d["y"], dtype=int),
                pred=np.asarray(d["pred"], dtype=int),
                decisions=[str(c) for c in d["decisions"]],
                note=str(d["note"]))
