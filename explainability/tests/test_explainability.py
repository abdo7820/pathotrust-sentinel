"""Tests for explainability improvement #6.

ALL tests run on SYNTHETIC mock models with known ground-truth
attribution. No histology numbers are produced or asserted here.

Run:  venv/bin/python -m pytest explainability/tests/ -q
       (from workspace/medtrust-v3/)
"""
import numpy as np
import pytest
import torch

from explainability import evaluation as ev
from explainability import methods as md
from explainability.mocks import (
    MockCNN, MockLinear, MockViT, distractor_mask, gt_mask,
    make_mock_image, mock_predict_fn, to_tensor, to_uint8,
)
from explainability.protocol import check_histology_prerequisites, select_samples

IMG = make_mock_image()
IMG_U8 = to_uint8(IMG)
X = to_tensor(IMG)
GT = gt_mask()
DIST = distractor_mask()
TARGET = 1


# ---------------------------------------------------------------------------
# Integrated Gradients
# ---------------------------------------------------------------------------

def test_ig_matches_closed_form_on_linear_model():
    """IG is exact for a linear model: (x - baseline) * w."""
    lin = MockLinear()
    _, attr_map = md.integrated_gradients(lin, X, TARGET, steps=50)
    exact = lin.exact_ig(X, torch.zeros_like(X))[0].numpy().sum(axis=0)
    assert np.abs(attr_map - exact).max() < 1e-4
    assert ev.localisation_mass(attr_map, GT) > 0.9
    assert ev.localisation_mass(attr_map, DIST) < 0.01


def test_ig_localises_signal_not_distractor_on_cnn():
    _, ig_map = md.integrated_gradients(MockCNN(), X, TARGET, steps=50)
    assert ev.localisation_mass(ig_map, GT) > 0.5
    assert ev.localisation_mass(ig_map, GT) > 10 * max(
        ev.localisation_mass(ig_map, DIST), 1e-6)


def test_ig_baseline_dependence_is_measured_not_hidden():
    cnn = MockCNN()
    baselines = {"zero": torch.zeros_like(X),
                 "grey": torch.full_like(X, 0.5)}
    r = ev.baseline_stability(cnn, X, TARGET, md.integrated_gradients,
                              baselines)
    assert set(r["pairwise_pearson"]) == {"zero_vs_grey"}
    assert -1.0 <= r["mean"] <= 1.0


# ---------------------------------------------------------------------------
# Grad-CAM + ViT applicability
# ---------------------------------------------------------------------------

def test_gradcam_localises_on_cnn():
    cam = md.gradcam(MockCNN(), X, TARGET)
    assert cam.shape == (64, 64)
    assert 0.0 <= cam.min() and cam.max() <= 1.0 + 1e-9
    assert ev.localisation_mass(cam, GT) > 0.5
    assert ev.localisation_mass(cam, GT) > 10 * max(
        ev.localisation_mass(cam, DIST), 1e-6)


def test_gradcam_applicability_cnn_yes_vit_no():
    cnn_info = md.gradcam_applicability(MockCNN())
    assert cnn_info["applicable"] is True
    vit_info = md.gradcam_applicability(MockViT(seed=0))
    assert vit_info["applicable"] is False
    assert "Conv2d" in vit_info["reason"]


def test_gradcam_refuses_vit_instead_of_faking_a_map():
    with pytest.raises(ValueError, match="inapplicable"):
        md.gradcam(MockViT(seed=0), X, TARGET)


# ---------------------------------------------------------------------------
# Patch attribution (occlusion) + v2 equivalence
# ---------------------------------------------------------------------------

def test_patch_attribution_localises_and_ignores_distractor():
    fn = mock_predict_fn(MockCNN())
    heat, drops = md.patch_attribution(fn, IMG_U8, TARGET, patch=16, stride=16)
    assert heat.shape == (64, 64)
    assert len(drops) == 16  # 4x4 patch grid on 64x64
    assert ev.localisation_mass(heat, GT) > 0.8
    assert ev.localisation_mass(heat, DIST) < 0.05
    # The GT patch (16,16) must drop the probability far more than the
    # distractor patch (48,48).
    assert drops[(16, 16)] > 10 * max(drops[(48, 48)], 1e-6)


def test_patch_attribution_matches_v2_occlusion_map():
    """Extension check: our patch attribution must agree with v2
    ``explain.occlusion_map`` on the same predict_fn (same algorithm,
    same fill), up to float tolerance."""
    import importlib.util
    from pathlib import Path
    spec = importlib.util.spec_from_file_location(
        "v2_explain", Path.home() / "workspace" / "space-build" / "medtrust"
        / "explain.py")
    v2 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(v2)
    fn = mock_predict_fn(MockCNN())
    ours, _ = md.patch_attribution(fn, IMG_U8, TARGET, patch=32, stride=16)
    theirs = v2.occlusion_map(fn, IMG_U8, TARGET, patch=32, stride=16)
    assert np.abs(ours - theirs).max() < 1e-6


def test_deletion_insertion_matches_v2_on_mock():
    import importlib.util
    from pathlib import Path
    spec = importlib.util.spec_from_file_location(
        "v2_explain", Path.home() / "workspace" / "space-build" / "medtrust"
        / "explain.py")
    v2 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(v2)
    fn = mock_predict_fn(MockCNN())
    heat, _ = md.patch_attribution(fn, IMG_U8, TARGET, patch=16, stride=16)
    ours = ev.deletion_insertion(fn, IMG_U8, heat, TARGET)
    theirs = v2.deletion_insertion(fn, IMG_U8, heat, TARGET)
    assert ours["deletion_auc"] == pytest.approx(theirs["deletion_auc"], abs=1e-9)
    assert ours["insertion_auc"] == pytest.approx(theirs["insertion_auc"], abs=1e-9)


def test_faithfulness_beats_random_on_mock_cnn():
    fn = mock_predict_fn(MockCNN())
    heat, _ = md.patch_attribution(fn, IMG_U8, TARGET, patch=16, stride=16)
    res = ev.deletion_insertion(fn, IMG_U8, heat, TARGET)
    rand = ev.random_baseline_auc(fn, IMG_U8, TARGET, n=3)
    assert res["deletion_auc"] < rand["deletion_auc"]
    assert res["insertion_auc"] > rand["insertion_auc"]
    # Modest absolute value is EXPECTED here, not a failure: the v2
    # deletion protocol fills occluded blocks with the image mean, and
    # for this spatial-sum mock a uniform mean fill still drives the
    # model (fill is not neutral). The honest bar is "beats random on
    # both curves", which holds; the fill-sensitivity lesson is carried
    # into PROTOCOL.md §4 (also test zero-fill on histology).
    assert ev.faithfulness_score(res, rand) > 0.10


# ---------------------------------------------------------------------------
# Stability / sensitivity
# ---------------------------------------------------------------------------

def test_stability_under_small_noise_is_high_for_ig():
    cnn = MockCNN()

    def attr(im):
        _, m = md.integrated_gradients(cnn, to_tensor(im), TARGET, steps=20)
        return m

    r = ev.stability_under_noise(attr, IMG, noise_sigma=0.02, n_seeds=3)
    assert r["pearson_mean"] > 0.9
    assert r["topk_overlap_mean"] > 0.7


def test_sensitivity_most_important_pixels_move_prediction_more():
    fn = mock_predict_fn(MockCNN())
    heat, _ = md.patch_attribution(fn, IMG_U8, TARGET, patch=16, stride=16)
    r = ev.sensitivity_check(fn, IMG_U8, heat, TARGET)
    assert r["delta_most"] > r["delta_least"]


def test_heatmap_similarity_primitives():
    a = np.arange(16.0).reshape(4, 4)
    assert ev.heatmap_pearson(a, a) == pytest.approx(1.0)
    assert ev.topk_overlap(a, a) == pytest.approx(1.0)
    assert ev.topk_overlap(a, -a) == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# Saturation failure mode (v2 M8)
# ---------------------------------------------------------------------------

def test_saturated_mock_collapses_occlusion_faithfulness():
    """Reproduces the v2 M8 failure: prob ~1.0 => occlusion drops ~0 =>
    faithfulness ~ random. The evaluation must DETECT it."""
    sat = MockCNN(scale=0.05)
    fn = mock_predict_fn(sat)
    prob = float(fn(IMG_U8[None])[0, TARGET])
    assert prob > 0.999
    heat, _ = md.patch_attribution(fn, IMG_U8, TARGET, patch=16, stride=16)
    res = ev.deletion_insertion(fn, IMG_U8, heat, TARGET)
    rand = ev.random_baseline_auc(fn, IMG_U8, TARGET, n=3)
    fs = ev.faithfulness_score(res, rand)
    assert fs < 0.15  # collapsed toward random
    diag = ev.diagnose_saturation(prob, fs, res["deletion_auc"],
                                  rand["deletion_auc"])
    assert diag["saturated"] is True
    assert diag["faithfulness_collapsed"] is True
    assert "SATURATED" in diag["verdict"]


def test_moderate_mock_is_not_flagged_saturated():
    fn = mock_predict_fn(MockCNN())
    prob = float(fn(IMG_U8[None])[0, TARGET])
    assert 0.5 < prob < 0.99
    heat, _ = md.patch_attribution(fn, IMG_U8, TARGET, patch=16, stride=16)
    res = ev.deletion_insertion(fn, IMG_U8, heat, TARGET)
    rand = ev.random_baseline_auc(fn, IMG_U8, TARGET, n=3)
    fs = ev.faithfulness_score(res, rand)
    diag = ev.diagnose_saturation(prob, fs, res["deletion_auc"],
                                  rand["deletion_auc"])
    assert diag["saturated"] is False
    assert diag["faithfulness_collapsed"] is False


# ---------------------------------------------------------------------------
# ViT-native attribution
# ---------------------------------------------------------------------------

def test_vit_attention_attribution_shape_and_normalisation():
    vit = MockViT(seed=0)
    patches, heat = md.vit_attention_attribution(vit, X)
    assert patches.shape == (16,)
    assert patches.sum() == pytest.approx(1.0)
    assert heat.shape == (64, 64)
    assert (patches >= 0).all()


def test_ig_runs_on_vit_where_gradcam_cannot():
    vit = MockViT(seed=0)
    _, ig_map = md.integrated_gradients(vit, X, TARGET, steps=20)
    assert ig_map.shape == (64, 64)
    assert np.isfinite(ig_map).all()


# ---------------------------------------------------------------------------
# Protocol: blocked gate + sample selection from stored logits
# ---------------------------------------------------------------------------

def test_histology_prerequisites_blocked_without_images():
    status = check_histology_prerequisites()
    assert status["status"] == "BLOCKED"
    assert status["n_tiles_found"] == 0
    assert any("tiles" in m for m in status["missing"])
    assert any("backbone" in m for m in status["missing"])


def test_sample_selection_runs_on_stored_logits():
    sel = select_samples(n_per_stratum=5)
    for split in ("val", "crcval"):
        s = sel["splits"][split]["strata"]
        # Val has only 10 reproduction errors; CRC-VAL has 380.
        assert s["incorrect"]["available"] > 0
        assert s["correct_moderate"]["available"] > 0
        assert len(s["incorrect"]["selected"]) <= 5
    # CRC-VAL incorrect stratum: ensemble-mean reproduction errors
    # (386) differ slightly from the v2 single-head count (397) and the
    # V3-rule caught count (380) — all three are reported, none is "the"
    # error count; the stratum must be large and fully selectable.
    n_crc_incorrect = sel["splits"]["crcval"]["strata"]["incorrect"]["available"]
    assert n_crc_incorrect >= 350
    assert len(sel["splits"]["crcval"]["strata"]["incorrect"]["selected"]) == 5
