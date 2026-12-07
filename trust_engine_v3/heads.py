"""REPRODUCTION heads for Trust Engine V3.

Retrains MLP heads from the staged embeddings with the documented
recipe -- MLP (512,), alpha 1e-3, early_stopping=True,
class_weight="balanced" -- using the verified v2 Classifier class
(read-only reuse from workspace/space-build/medtrust). No frozen
v1/v2 .pkl model is ever loaded.

Ensemble = 5 MLP seeds (0, 1, 2, 3, 4). Seed 0 is the primary single
head used for the v2-rule comparison.
"""
import sys
from pathlib import Path

import numpy as np
from scipy.special import softmax

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "space-build"))
from medtrust.classifier import Classifier, evaluate  # noqa: E402

ENSEMBLE_SEEDS = (0, 1, 2, 3, 4)
RECIPE = dict(kind="mlp", n_classes=9, class_weight="balanced")


def train_ensemble(X_train, y_train, seeds=ENSEMBLE_SEEDS, verbose=True):
    """Fit one Classifier per seed. Returns list of fitted classifiers."""
    members = []
    for s in seeds:
        m = Classifier(seed=s, **RECIPE)
        m.fit(X_train, y_train)
        members.append(m)
        if verbose:
            print(f"  seed {s}: fitted (n_iter={m.m.n_iter_})", flush=True)
    return members


def member_logits(members, X):
    """(M, N, K) logits, one row-block per ensemble member."""
    return np.stack([m.logits(X) for m in members])


def head_report(members, X, y, seeds=ENSEMBLE_SEEDS):
    """Per-seed + ensemble-mean accuracy / macro-F1 / error count on (X, y)."""
    out = {}
    L = member_logits(members, X)
    for i, s in enumerate(seeds[:len(members)]):
        ev = evaluate(y, L[i])
        out[f"seed{s}"] = dict(accuracy=ev["accuracy"], macro_f1=ev["macro_f1"],
                               errors=int((L[i].argmax(1) != y).sum()))
    Pmean = softmax(L, -1).mean(0)
    Lmean = np.log(np.clip(Pmean, 1e-12, 1))
    ev = evaluate(y, Lmean)
    out["ensemble_mean"] = dict(accuracy=ev["accuracy"], macro_f1=ev["macro_f1"],
                                errors=int((Lmean.argmax(1) != y).sum()))
    return out
