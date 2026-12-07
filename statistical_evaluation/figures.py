"""Reliability-diagram figures (#7, item 1).

One figure per split (val, crcval): calibrated (T=1.3098) vs raw (T=1.0)
side by side, 15 equal-width bins, bar = bin accuracy, marker = bin
mean confidence, diagonal = perfect calibration. Bin counts annotated
above non-empty bars. Bins use the logit-averaging rule throughout
(probs and pred from the same rule), so the diagrams agree exactly
with the audit's ECE numbers.
"""
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from .metrics import reliability_bins  # noqa: E402


def plot_reliability_diagram(probs_cal, probs_raw, y, pred_logit, path,
                             title):
    """Two-panel reliability diagram; returns the per-bin tables used."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
    for ax, probs, label in ((axes[0], probs_cal, "Calibrated (T=1.3098)"),
                             (axes[1], probs_raw, "Raw (T=1.0)")):
        bins = reliability_bins(probs, y, pred_logit, n_bins=15)
        centres = np.array([(b["lo"] + b["hi"]) / 2 for b in bins])
        acc = np.array([b["accuracy"] if b["n"] > 0 else np.nan for b in bins])
        conf = np.array([b["mean_conf"] if b["n"] > 0 else np.nan for b in bins])
        ns = np.array([b["n"] for b in bins])
        width = 1.0 / 15
        ax.bar(centres[ns > 0], acc[ns > 0], width=width * 0.9,
               color="#4C72B0", edgecolor="white", label="accuracy")
        ax.plot(centres[ns > 0], conf[ns > 0], "o-", color="#DD8452",
                label="mean confidence")
        ax.plot([0, 1], [0, 1], "k--", lw=1, label="perfect calibration")
        for c, a, n_b in zip(centres[ns > 0], acc[ns > 0], ns[ns > 0]):
            ax.text(c, min(a + 0.03, 0.97), f"n={n_b}", ha="center",
                    va="bottom", fontsize=7)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.02)
        ax.set_xlabel("confidence (max probability)")
        ax.set_title(label)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("accuracy")
    axes[0].legend(fontsize=8, loc="upper left")
    fig.suptitle(title)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return {label: reliability_bins(p, y, pred_logit, n_bins=15)
            for label, p in (("calibrated", probs_cal), ("raw", probs_raw))}
