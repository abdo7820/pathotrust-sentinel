"""Mock-validation runner — PathoTrust v3, improvement #6.

Runs every attribution method on the mock models with known ground-truth
attribution and writes SYNTHETIC results to
``explainability/results/mock_validation.json``.

Run:  venv/bin/python -m explainability.run_mock_validation
        (from workspace/medtrust-v3/)
"""
import json
import time
from pathlib import Path

import numpy as np
import torch

from explainability import evaluation as ev
from explainability import methods as md
from explainability.mocks import (
    MockCNN, MockLinear, MockViT, gt_mask, make_mock_image,
    mock_predict_fn, to_tensor, to_uint8,
)

HERE = Path(__file__).resolve().parent
OUT = HERE / "results" / "mock_validation.json"

TARGET = 1  # class index of the "signal present" logit


def _faithfulness(predict_fn, img_u8, heat):
    res = ev.deletion_insertion(predict_fn, img_u8, heat, TARGET)
    rand = ev.random_baseline_auc(predict_fn, img_u8, TARGET, n=3)
    return res, rand, ev.faithfulness_score(res, rand)


def main():
    t0 = time.time()
    results = {"label": "SYNTHETIC / MOCK ONLY — not histology results",
               "methods": {}}
    img = make_mock_image()
    img_u8 = to_uint8(img)
    x = to_tensor(img)
    gt = gt_mask()
    prob_cnn = None

    # --- MockLinear: IG must equal the closed form -------------------------
    lin = MockLinear()
    attr_ch, attr_map = md.integrated_gradients(lin, x, TARGET, steps=50)
    exact = lin.exact_ig(x, torch.zeros_like(x))[0].numpy().sum(axis=0)
    ig_err = float(np.abs(attr_map - exact).max())
    results["methods"]["linear_ig_exact"] = {
        "max_abs_error_vs_closed_form": ig_err,
        "localisation_mass_gt": ev.localisation_mass(attr_map, gt),
    }

    # --- MockCNN (moderate confidence): IG / Grad-CAM / patch ------------
    cnn = MockCNN(scale=0.002)
    predict_fn = mock_predict_fn(cnn)
    prob_cnn = float(predict_fn(img_u8[None])[0, TARGET])
    _, ig_map = md.integrated_gradients(cnn, x, TARGET, steps=50)
    cam = md.gradcam(cnn, x, TARGET)
    patch_heat, drops = md.patch_attribution(predict_fn, img_u8, TARGET,
                                             patch=16, stride=16)
    for name, heat in (("ig", ig_map), ("gradcam", cam),
                       ("patch_occlusion", patch_heat)):
        res, rand, fs = _faithfulness(predict_fn, img_u8, heat)
        results["methods"][f"cnn_{name}"] = {
            "prob_target": prob_cnn,
            "localisation_mass_gt": ev.localisation_mass(heat, gt),
            "localisation_mass_distractor":
                ev.localisation_mass(heat, np.zeros_like(gt) | _dist_mask()),
            "deletion_auc": res["deletion_auc"],
            "insertion_auc": res["insertion_auc"],
            "random_deletion_auc": rand["deletion_auc"],
            "random_insertion_auc": rand["insertion_auc"],
            "faithfulness": fs,
        }

    # IG stability: noise + baselines (CNN, moderate confidence)
    def ig_attr(im_float):
        _, m = md.integrated_gradients(cnn, to_tensor(im_float), TARGET,
                                       steps=20)
        return m

    results["methods"]["cnn_ig_stability"] = ev.stability_under_noise(
        ig_attr, img, noise_sigma=0.02, n_seeds=3)
    baselines = {"zero": torch.zeros_like(x),
                 "grey": torch.full_like(x, 0.5),
                 "channel_mean": x.mean(dim=(2, 3), keepdim=True).expand_as(x)}
    results["methods"]["cnn_ig_baseline_stability"] = ev.baseline_stability(
        cnn, x, TARGET, md.integrated_gradients, baselines)

    # Sensitivity: patch-occlusion map should localise the decision
    results["methods"]["cnn_patch_sensitivity"] = ev.sensitivity_check(
        predict_fn, img_u8, patch_heat, TARGET)

    # --- Saturated MockCNN: v2 M8 failure mode ----------------------------
    sat = MockCNN(scale=0.05)
    sat_fn = mock_predict_fn(sat)
    prob_sat = float(sat_fn(img_u8[None])[0, TARGET])
    sat_heat, _ = md.patch_attribution(sat_fn, img_u8, TARGET,
                                       patch=16, stride=16)
    res, rand, fs = _faithfulness(sat_fn, img_u8, sat_heat)
    diag = ev.diagnose_saturation(prob_sat, fs, res["deletion_auc"],
                                  rand["deletion_auc"])
    results["methods"]["cnn_saturated_occlusion"] = {
        "prob_target": prob_sat,
        "localisation_mass_gt": ev.localisation_mass(sat_heat, gt),
        "deletion_auc": res["deletion_auc"],
        "random_deletion_auc": rand["deletion_auc"],
        "faithfulness": fs,
        "diagnosis": diag,
    }

    # --- MockViT: Grad-CAM must refuse; IG + attention run ----------------
    vit = MockViT(seed=0)
    info = md.gradcam_applicability(vit)
    results["methods"]["vit_gradcam_applicability"] = info
    try:
        md.gradcam(vit, x, TARGET)
        gradcam_refused = False
    except ValueError:
        gradcam_refused = True
    _, vit_ig = md.integrated_gradients(vit, x, TARGET, steps=20)
    vit_fn = mock_predict_fn(vit)
    prob_vit = float(vit_fn(img_u8[None])[0, TARGET])
    attn_patches, attn_heat = md.vit_attention_attribution(vit, x)
    results["methods"]["vit"] = {
        "gradcam_refused": gradcam_refused,
        "prob_target": prob_vit,
        "ig_localisation_mass_gt": ev.localisation_mass(vit_ig, gt),
        "attention_localisation_mass_gt":
            ev.localisation_mass(attn_heat, gt),
        "attention_patch_sum": float(attn_patches.sum()),
    }

    results["runtime_seconds"] = round(time.time() - t0, 1)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))
    print(f"\nWrote {OUT} in {results['runtime_seconds']}s")
    return results


def _dist_mask():
    from explainability.mocks import distractor_mask
    return distractor_mask()


if __name__ == "__main__":
    main()
