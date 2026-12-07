"""Mock models with KNOWN ground-truth attribution (SYNTHETIC only).

Two mocks are provided, both hand-built with fixed weights — nothing is
trained, so the ground truth is exact by construction:

* ``MockLinear`` — a linear model on the flattened image. Integrated
  Gradients is *exactly* ``(x - baseline) * w`` for a linear model, so IG
  can be checked against a closed-form answer.
* ``MockCNN`` — a tiny CNN whose only signal channel is channel 0: a
  bright square drives the prediction; an equally bright distractor square
  in channel 1 is ignored by construction (all channel-1/2 conv weights
  are exactly 0). Ground truth = the signal square's mask.
* ``MockViT`` — a tiny patch transformer (patch embedding + one encoder
  layer + CLS head). Used to demonstrate that Grad-CAM does NOT apply to
  ViT-style models (no Conv2d layer) while IG and attention attribution do.

All images are 64x64x3 float in [0, 1] unless stated otherwise.
"""
import numpy as np
import torch
import torch.nn as nn

H = W = 64
# Signal square (ground truth) and distractor square, non-overlapping.
GT_Y, GT_X, GT_S = 16, 16, 16          # rows 16..31, cols 16..31
DIST_Y, DIST_X, DIST_S = 48, 48, 16    # rows 48..63, cols 48..63 (patch-aligned)


def make_mock_image(signal_value=1.0, distractor_value=1.0, background=0.0, seed=0):
    """64x64x3 image: bright square in ch0 (signal), bright square in ch1
    (distractor, model-blind), black background elsewhere (so the signal
    square is the SOLE driver of the prediction — the ground truth is
    exact, not diluted by a background contribution)."""
    rng = np.random.default_rng(seed)
    img = np.full((H, W, 3), background, dtype=np.float32)
    img += rng.normal(0, 0.005, size=img.shape).astype(np.float32)
    img[GT_Y:GT_Y + GT_S, GT_X:GT_X + GT_S, 0] = signal_value
    img[DIST_Y:DIST_Y + DIST_S, DIST_X:DIST_X + DIST_S, 1] = distractor_value
    return np.clip(img, 0, 1)


def gt_mask():
    """Boolean (64, 64) mask of the signal square."""
    m = np.zeros((H, W), dtype=bool)
    m[GT_Y:GT_Y + GT_S, GT_X:GT_X + GT_S] = True
    return m


def distractor_mask():
    m = np.zeros((H, W), dtype=bool)
    m[DIST_Y:DIST_Y + DIST_S, DIST_X:DIST_X + DIST_S] = True
    return m


def to_tensor(img):
    """(H,W,3) float [0,1] -> (1,3,H,W) torch float."""
    return torch.from_numpy(np.ascontiguousarray(img).transpose(2, 0, 1))[None]


def to_uint8(img):
    return (np.clip(img, 0, 1) * 255).round().astype(np.uint8)


class MockLinear(nn.Module):
    """logit_1 = w . x_flat, logit_0 = -logit_1.

    w is nonzero only inside the GT square on channel 0 (value 1/n_gt),
    so the exact IG attribution is (x - baseline) * w.
    """

    def __init__(self):
        super().__init__()
        w = torch.zeros(3 * H * W)
        idx = []
        for y in range(GT_Y, GT_Y + GT_S):
            for x in range(GT_X, GT_X + GT_S):
                idx.append(0 * H * W + y * W + x)  # channel 0
        w[idx] = 1.0 / len(idx)
        self.register_buffer("w", w)

    def forward(self, x):
        s = (x.reshape(x.shape[0], -1) * self.w).sum(dim=1, keepdim=True)
        return torch.cat([-s, s], dim=1)

    def exact_ig(self, x, baseline):
        """Closed-form IG attribution, shape (3,H,W)."""
        return (x - baseline) * self.w.reshape(3, H, W)


class MockCNN(nn.Module):
    """conv1 (3->8, 3x3 avg on ch0 only) -> ReLU -> conv2 (8->1, 1x1,
    only filter 0) -> spatial sum -> logits [-s, +s].

    ``scale`` controls saturation: scale=0.002 gives a moderate-confidence
    prediction (prob ~0.74 on the standard mock image); scale=0.05
    saturates the softmax (prob ~1.0) and reproduces the v2 M8 failure
    mode where occlusion faithfulness collapses.
    """

    def __init__(self, scale=0.002):
        super().__init__()
        self.scale = scale
        self.conv1 = nn.Conv2d(3, 8, 3, padding=1, bias=False)
        self.conv2 = nn.Conv2d(8, 1, 1, bias=False)
        with torch.no_grad():
            self.conv1.weight.zero_()
            self.conv1.weight[0, 0] = 1.0 / 9.0  # 3x3 average, channel 0 only
            self.conv2.weight.zero_()
            self.conv2.weight[0, 0] = 1.0

    def forward(self, x):
        f = torch.relu(self.conv1(x))
        f = self.conv2(f)  # (N,1,H,W) feature map
        s = self.scale * f.flatten(1).sum(dim=1, keepdim=True)
        return torch.cat([-s, s], dim=1)


class MockViT(nn.Module):
    """Tiny ViT-style model: 16x16 patches (16 patches) + CLS token, one
    transformer encoder layer, linear head on the CLS token. No Conv2d
    anywhere — Grad-CAM is architecturally inapplicable (see
    ``gradcam_applicability``). Attention weights of the encoder layer are
    stored on ``self.last_attn`` after each forward pass.
    """

    def __init__(self, patch=16, dim=32, nhead=4, seed=0):
        super().__init__()
        torch.manual_seed(seed)
        self.patch = patch
        self.dim = dim
        self.n_patch = (H // patch) * (W // patch)
        self.proj = nn.Linear(3 * patch * patch, dim)
        self.cls = nn.Parameter(torch.randn(1, 1, dim) * 0.02)
        self.pos = nn.Parameter(torch.randn(1, 1 + self.n_patch, dim) * 0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=dim, nhead=nhead, dim_feedforward=64,
            batch_first=True, dropout=0.0, activation="gelu")
        self.encoder = nn.TransformerEncoder(layer, num_layers=1)
        self.head = nn.Linear(dim, 2)
        self.last_attn = None

    def forward(self, x):
        n, _, h, w = x.shape
        p = self.patch
        patches = x.unfold(2, p, p).unfold(3, p, p)  # (N,3,H/p,W/p,p,p)
        patches = patches.permute(0, 2, 3, 1, 4, 5).reshape(
            n, self.n_patch, -1)
        z = self.proj(patches)
        z = torch.cat([self.cls.expand(n, -1, -1), z], dim=1) + self.pos
        z0 = z  # pre-encoder tokens: the attention is computed on these.
        z = self.encoder(z)
        # Recompute the encoder layer's self-attention weights from z0
        # (TransformerEncoderLayer calls its attention with
        # need_weights=False, so the weights are not returned; recomputing
        # from the layer's own in-projection is exact for this layer).
        with torch.no_grad():
            attn_mod = self.encoder.layers[0].self_attn
            d = self.dim
            nhead = attn_mod.num_heads
            head_dim = d // nhead
            W = attn_mod.in_proj_weight  # (3d, d)
            b = attn_mod.in_proj_bias    # (3d,)
            qkv = z0 @ W.T
            if b is not None:
                qkv = qkv + b
            q, k, _ = qkv.chunk(3, dim=-1)
            q = q.reshape(n, -1, nhead, head_dim).transpose(1, 2)
            k = k.reshape(n, -1, nhead, head_dim).transpose(1, 2)
            scores = (q @ k.transpose(-2, -1)) / (head_dim ** 0.5)
            self.last_attn = torch.softmax(scores, dim=-1)  # (N,heads,T,T)
        return self.head(z[:, 0])


def mock_predict_fn(model, device="cpu"):
    """Wrap a torch model (float (N,3,H,W) -> logits) as the v2
    model-agnostic ``predict_fn``: uint8 (N,H,W,3) -> softmax probs (N,K)."""
    model.eval()

    def predict_fn(batch_uint8):
        x = torch.from_numpy(
            np.ascontiguousarray(batch_uint8).transpose(0, 3, 1, 2)
        ).float() / 255.0
        with torch.no_grad():
            logits = model(x)
        return torch.softmax(logits, dim=1).numpy()

    return predict_fn
