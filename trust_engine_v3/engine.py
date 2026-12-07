"""TrustEngineV3: the integrated engine (improvement #2).

Holds the fitted ensemble (5 REPRODUCTION MLP seeds), the temperature
calibrator, the OOD detectors and the CALIB-fitted thresholds, and
produces the 4-category trust report for one sample or a batch.
"""
import numpy as np
from scipy.special import softmax

from . import signals as S
from . import thresholds as T
from .data import CLASSES


class TrustEngineV3:
    def __init__(self, member_classifiers, calibrator, ood_detectors, thr,
                 target_error=T.TARGET_ERROR):
        self.members = member_classifiers   # list of fitted v2 Classifier(mlp)
        self.cal = calibrator
        self.det = ood_detectors
        self.thr = thr
        self.target_error = target_error

    # -- batch ---------------------------------------------------------
    def batch_signals(self, X):
        """All 7 signals for an (N, 1024) embedding matrix."""
        member_logits = np.stack([m.logits(X) for m in self.members])
        sig = S.ensemble_logits_to_signals(member_logits, calibrator=self.cal)
        ood = S.ood_scores(self.det, X)
        sig.update(ood)
        sig["pred"] = softmax(member_logits, -1).mean(0).argmax(1)
        return sig

    def batch_decide(self, X):
        sig = self.batch_signals(X)
        cats, n_unc, n_ood = T.decide(sig, self.thr)
        return cats, sig, n_unc, n_ood

    # -- single sample -------------------------------------------------
    def report(self, embedding, image_id=None, model_id="pathotrust-v3-reproduction"):
        cats, sig, n_unc, n_ood = self.batch_decide(np.asarray(embedding)[None].astype(np.float32))
        pred = int(sig["pred"][0])
        notes = []
        if cats[0] == T.OOD:
            notes.append("Embedding is far from the training distribution "
                         f"({int(n_ood[0])} OOD signal(s) above threshold).")
        elif cats[0] == T.UNCERTAIN:
            notes.append("One uncertainty signal outside the validated range.")
        elif cats[0] == T.REVIEW:
            notes.append(f"{int(n_unc[0])} uncertainty signal(s) triggered"
                         + (f" and {int(n_ood[0])} OOD signal(s)" if n_ood[0] else "")
                         + "; human review required.")
        return dict(predicted_class=CLASSES[pred],
                    calibrated_confidence=float(sig["conf"][0]),
                    entropy=float(sig["entropy"][0]),
                    margin=float(sig["margin"][0]),
                    mutual_information=float(sig["mi"][0]),
                    knn_ood=float(sig["knn"][0]),
                    mahalanobis=float(sig["maha"][0]),
                    energy=float(sig["energy"][0]),
                    status=cats[0],
                    human_review=bool(cats[0] != T.RELIABLE),
                    notes=notes, image_id=image_id, model_id=model_id)
