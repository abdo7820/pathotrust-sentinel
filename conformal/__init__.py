"""Conformal prediction for PathoTrust (improvement #3).

Additional reliability layer on top of the #2 REPRODUCTION 5-seed MLP
ensemble probabilities (ensemble-mean logits from
``trust_engine_v3/results/logits.npz``, temperature T=1.3098 fitted on
calib). Three methods:

* Split Conformal Prediction (Vovk et al.): score s = 1 - p_true.
* Adaptive Prediction Sets, APS (Romano et al. 2020): score = cumulative
  sorted probability up to and including the true class, with a uniform
  randomisation term u * p_true (u ~ U(0,1), seeded for reproducibility).
* Regularized APS, RAPS (Angelopoulos et al. 2021): APS score plus a
  penalty lambda * max(rank - k_reg, 0) that discourages large sets.

Validity rests on exchangeability of calib and evaluation samples; see
the report for the (violated-in-part) assumptions on this data.

No frozen model .pkl is loaded anywhere: inputs are the stored
REPRODUCTION logits only.
"""
