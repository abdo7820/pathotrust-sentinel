"""Detection sensitivity / false-alarm rates for shift detection.

A per-sample drift score turns "is this sample shifted?" into a binary
decision problem: in-distribution samples are the negative class,
shifted samples the positive class. Reported per score:

  AUROC        area under the ROC for shifted-vs-in-dist (higher = the
               score separates shifted from in-dist better).
  FPR@TPR95    false-positive (in-dist flagged) rate when the threshold
               is set so 95% of shifted samples are flagged.
  FAR@val95    false-alarm rate on the SHIFTED set when the threshold is
               the 95th percentile of the IN-DIST (val) scores -- i.e.
               the fraction of shifted samples that would be flagged by
               a threshold fitted on in-dist data alone (the honest
               deployment number: 5% FAR on in-dist by construction).

Thresholds are fitted on val/calib only; CRC-VAL is never used to fit.
"""
import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve


def detection_metrics(s_in, s_out, higher_is_shifted=True):
    """AUROC / FPR@TPR95 / FAR@95th-pct-of-in-dist for one score.

    s_in: scores of in-distribution samples; s_out: shifted samples.
    If higher_is_shifted is False the score is negated first (e.g.
    confidence, where low = shifted).
    """
    s_in = np.asarray(s_in, dtype=np.float64)
    s_out = np.asarray(s_out, dtype=np.float64)
    if not higher_is_shifted:
        s_in, s_out = -s_in, -s_out
    y = np.r_[np.zeros(len(s_in)), np.ones(len(s_out))]
    s = np.r_[s_in, s_out]
    auroc = float(roc_auc_score(y, s))
    fpr, tpr, _ = roc_curve(y, s)
    # FPR at the smallest threshold achieving TPR >= 0.95.
    idx = np.argmax(tpr >= 0.95)
    fpr95 = float(fpr[idx])
    thr95 = float(np.percentile(s_in, 95))
    far95 = float((s_out >= thr95).mean())  # shifted flagged at val-95 thr
    return dict(auroc=auroc, fpr95=fpr95, far_at_val95=far95,
                thr_val95=thr95)


def combined_rank_score(score_dict, ref_dict):
    """Mean percentile-rank combination of several drift scores.

    Each score is converted to its percentile rank against its own
    reference (calib) distribution, then averaged. Scale-free, so KNN
    distances and energies can be combined without normalisation.
    score_dict: name -> (N,) scores to rank; ref_dict: name -> reference
    scores of the same metric. Returns (N,) ranks in [0, 1].
    """
    ranks = []
    for name, s in score_dict.items():
        ref = np.sort(np.asarray(ref_dict[name], dtype=np.float64))
        r = np.searchsorted(ref, np.asarray(s, dtype=np.float64),
                            side="right") / len(ref)
        ranks.append(r)
    return np.mean(ranks, axis=0)
