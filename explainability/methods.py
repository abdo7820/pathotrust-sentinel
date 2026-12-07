"""Attribution methods — PathoTrust v3, improvement #6 (SYNTHETIC validation).

Three methods, with explicit applicability notes:

* ``integrated_gradients`` — gradient-based, model-agnostic for any
  differentiable torch model (CNN *and* ViT). Baseline-dependent; see
  ``evaluation.baseline_stability``.
* ``gradcam`` — Grad-CAM (Selvaraju et al. 2017). Requires a convolutional
  feature map: it is applicable to CNNs and to hybrid models that expose a
  Conv2d layer, and NOT architecturally applicable to a pure ViT, whose
  "feature map" is a sequence of patch tokens with no spatial convolution.
  Forcing Grad-CAM onto ViT internals (e.g. reshaping patch tokens into a
  grid and treating them as a conv map) produces a map, but it is not
  Grad-CAM: the weights are not gradients of a convolutional activation
  and the spatial structure is imposed, not learned. Use
  ``vit_attention_attribution`` (or IG) for ViT instead. Phikon-v2 is a
  ViT (ViT-L/16-style, DINOv2-pretrained): Grad-CAM does NOT apply to it
  directly. ``gradcam_applicability`` encodes this check.
* ``patch_attribution`` — occlusion at patch level, extending v2
  ``explain.occlusion_map`` (same predict_fn interface, batched, with a
  per-patch drop table and a choice of fill). Model-agnostic; works for
  any model behind predict_fn, including the Phikon-v2 + head pipeline
  once images exist.

All torch methods take a float tensor (1,3,H,W) in [0,1] and return a
( H, W) numpy map in [0,1] unless stated otherwise.
"""
import numpy as np
import torch
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Integrated Gradients (Sundararajan et al. 2017)
# ---------------------------------------------------------------------------

def integrated_gradients(model, x, target, baseline=None, steps=50):
    """IG attribution for one image.

    Returns (attr_channels, attr_map): attr_channels (3,H,W) signed
    attribution, attr_map (H,W) = sum over channels. Uses the trapezoid
    rule over ``steps`` interpolated inputs between baseline and x.
    """
    model.eval()
    if baseline is None:
        baseline = torch.zeros_like(x)
    x = x.detach()
    baseline = baseline.detach()
    total_grad = torch.zeros_like(x)
    alphas = torch.linspace(0, 1, steps + 1)
    for i in range(steps + 1):
        a = alphas[i]
        xi = baseline + a * (x - baseline)
        xi.requires_grad_(True)
        logits = model(xi)
        score = logits[0, target]
        grad = torch.autograd.grad(score, xi)[0]
        w = 1.0 / steps
        if i in (0, steps):
            w *= 0.5  # trapezoid end weights
        total_grad = total_grad + w * grad
    attr = (x - baseline) * total_grad
    attr_map = attr.sum(dim=1)[0].detach().numpy()
    return attr[0].detach().numpy(), attr_map


def normalise_map(m):
    """Scale a heatmap to [0, 1] by its max absolute value (0 if flat)."""
    m = np.asarray(m, dtype=float)
    mx = np.abs(m).max()
    return m / mx if mx > 0 else m.copy()


# ---------------------------------------------------------------------------
# Grad-CAM
# ---------------------------------------------------------------------------

_VIT_MARKERS = ("patch_embed", "blocks", "attn", "transformer", "vit")


def gradcam_applicability(model):
    """Decide whether Grad-CAM applies to ``model``.

    Returns dict(applicable, reason, conv_layers, vit_markers). A model is
    applicable iff it contains at least one Conv2d module and shows no
    ViT markers; a pure ViT (no Conv2d) is inapplicable by architecture,
    and a hybrid is flagged for manual review.
    """
    conv_layers = [n for n, m in model.named_modules()
                   if isinstance(m, torch.nn.Conv2d)]
    markers = [n for n, _ in model.named_modules()
               if any(k in n.lower() for k in _VIT_MARKERS)]
    has_vit = len(markers) > 0 or "vit" in type(model).__name__.lower()
    if conv_layers and not has_vit:
        return {"applicable": True,
                "reason": f"{len(conv_layers)} Conv2d layer(s), no ViT markers.",
                "conv_layers": conv_layers, "vit_markers": markers}
    if not conv_layers:
        return {"applicable": False,
                "reason": "No Conv2d layer: Grad-CAM needs a convolutional "
                          "feature map. Pure ViT / MLP-head models cannot "
                          "use Grad-CAM; use IG or attention attribution.",
                "conv_layers": conv_layers, "vit_markers": markers}
    return {"applicable": False,
            "reason": "Hybrid model (Conv2d present but ViT markers found): "
                      "Grad-CAM on the conv part is possible but the map "
                      "does not explain the transformer stages; review "
                      "manually before trusting it.",
            "conv_layers": conv_layers, "vit_markers": markers}


def gradcam(model, x, target, layer_name=None):
    """Grad-CAM heatmap (H,W) in [0,1] for one image.

    ``layer_name``: name of the Conv2d layer to explain (default: the last
    Conv2d in the model). Raises ValueError if Grad-CAM is inapplicable
    (see ``gradcam_applicability``) — it refuses to silently produce a
    map for a ViT.
    """
    info = gradcam_applicability(model)
    if not info["applicable"]:
        raise ValueError("Grad-CAM inapplicable: " + info["reason"])
    layer_name = layer_name or info["conv_layers"][-1]
    layer = dict(model.named_modules())[layer_name]
    activations, gradients = {}, {}

    def fwd_hook(mod, inp, out):
        activations["a"] = out.detach()

    def bwd_hook(mod, gin, gout):
        gradients["g"] = gout[0].detach()

    h1 = layer.register_forward_hook(fwd_hook)
    h2 = layer.register_full_backward_hook(bwd_hook)
    try:
        model.eval()
        x = x.detach().clone().requires_grad_(True)
        logits = model(x)
        model.zero_grad(set_to_none=True)
        logits[0, target].backward()
    finally:
        h1.remove()
        h2.remove()
    a = activations["a"][0]          # (C, h, w)
    g = gradients["g"][0]            # (C, h, w)
    weights = g.mean(dim=(1, 2))     # global-average-pooled gradients
    cam = torch.relu((weights[:, None, None] * a).sum(dim=0))
    cam = F.interpolate(cam[None, None], size=x.shape[2:],
                        mode="bilinear", align_corners=False)[0, 0]
    cam = cam.detach().numpy()
    mx = cam.max()
    return cam / mx if mx > 0 else cam


# ---------------------------------------------------------------------------
# ViT-native attribution: last-layer attention from the CLS token
# ---------------------------------------------------------------------------

def vit_attention_attribution(model, x, patch=16):
    """Attention attribution for a ViT-style model.

    Mean over heads of the CLS token's attention to each patch token in
    the last encoder layer, reshaped to the patch grid and upsampled to
    (H, W). Returns (patch_map (n_patch,), heatmap (H,W)) with the patch
    map summing to 1 over patch tokens (CLS self-attention excluded and
    the remainder renormalised). This is an *attention* map, not a
    gradient attribution: it shows where the CLS token looked, not what
    drove the logit. Report it as such; validate it with the same
    faithfulness tests as any other map (deletion/insertion), and do not
    present attention alone as proof of explanation quality.
    """
    model.eval()
    with torch.no_grad():
        _ = model(x)
    attn = model.last_attn  # (N, heads, T, T), T = 1 + n_patch
    if attn is None:
        raise ValueError("Model did not store last-layer attention weights.")
    cls_attn = attn[0].mean(dim=0)[0, 1:]  # (n_patch,), CLS -> patches
    cls_attn = cls_attn / cls_attn.sum()
    n_patch = cls_attn.shape[0]
    side = int(round(n_patch ** 0.5))
    grid = cls_attn.reshape(side, side).numpy()
    heat = np.kron(grid, np.ones((patch, patch)))
    return cls_attn.numpy(), heat


# ---------------------------------------------------------------------------
# Patch-level attribution (occlusion), extending v2 explain.occlusion_map
# ---------------------------------------------------------------------------

def patch_attribution(predict_fn, img, target, patch=16, stride=16,
                      fill="mean"):
    """Occlusion attribution on a patch grid.

    ``img``: (H,W,3) uint8. ``fill``: "mean" (image mean colour, as in v2)
    or "zero" (black). Returns (heatmap (H,W), drops dict) where drops maps
    (y, x) patch origins to the probability drop of ``target`` when that
    patch is occluded. Batched in a single predict_fn call, unlike the
    per-patch loop a naive implementation would use.
    """
    img = np.asarray(img)
    h, w, _ = img.shape
    if fill == "mean":
        fill_val = img.mean(axis=(0, 1))
    elif fill == "zero":
        fill_val = np.zeros(3)
    else:
        raise ValueError("fill must be 'mean' or 'zero'")
    base = float(predict_fn(img[None])[0, target])
    ys = list(range(0, h - patch + 1, stride))
    xs = list(range(0, w - patch + 1, stride))
    batch, boxes = [], []
    for y in ys:
        for x in xs:
            o = img.copy()
            o[y:y + patch, x:x + patch] = fill_val
            batch.append(o)
            boxes.append((y, x))
    probs = predict_fn(np.stack(batch))[:, target]
    drops = {box: float(base - p) for box, p in zip(boxes, probs)}
    heat = np.zeros((h, w))
    cnt = np.zeros((h, w))
    for (y, x), d in drops.items():
        heat[y:y + patch, x:x + patch] += d
        cnt[y:y + patch, x:x + patch] += 1
    return heat / np.maximum(cnt, 1), drops
