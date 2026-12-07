"""Image-level corruption pipeline (brightness, contrast, colour,
Gaussian noise, blur, JPEG artefacts) -- code + unit tests only.

EXPERIMENT STATUS: BLOCKED. No raw histology images are reachable:
  * Local workspace: only embeddings + manifest.csv are staged. The
    manifest paths (data/raw/NCT_CRC_HE_100K/...) do not exist locally.
  * Google Drive (read-only check 2026-12-07): the raw dataset exists
    only as split archive parts (NCT-CRC-HE-100K.part08 ... .part27+),
    not as extracted images. Extracting it means downloading ~15 GB
    and unpacking 100k TIFFs, which the task explicitly forbids
    ("Do NOT download the 15 GB Zenodo dataset").
So no image-corruption result in this step is real; every function below
is verified only on synthetic arrays by the pytest suite, and
run_image_corruption_experiment() reports the block instead of
fabricating numbers.

When raw images ARE available (extracted locally, or a small labelled
sample), the intended experiment is: for each corruption x severity,
re-extract phikon2 embeddings of the corrupted val tiles, recompute the
drift metrics in drift.py against the clean train reference, and report
AUROC/FPR95 of the drift scores (corrupted vs clean val) exactly as the
synthetic proxy does now -- then the proxy numbers can be replaced by
real ones. The function signatures here are written so the runner needs
only an embedding extractor plugged in.
"""
from io import BytesIO

import numpy as np
from scipy import ndimage

CORRUPTIONS = {
    "brightness": [0.7, 1.3],          # multiplicative luminance factor
    "contrast": [0.7, 1.3],            # factor around the image mean
    "saturation": [0.5, 1.5],          # colour saturation factor
    "gaussian_noise": [10.0, 25.0],    # sigma in 0-255 intensity units
    "gaussian_blur": [1.0, 2.0],       # sigma in pixels
    "jpeg": [75, 30],                  # JPEG quality (lower = worse)
}


def _check_img(img):
    img = np.asarray(img)
    if img.ndim != 3 or img.shape[2] != 3:
        raise ValueError(f"expected an (H, W, 3) RGB array, got shape {img.shape}")
    if img.dtype != np.uint8:
        raise ValueError(f"expected uint8 input, got {img.dtype}")
    return img


def brightness(img, factor):
    """Scale all channels by `factor` (factor > 1 brightens)."""
    img = _check_img(img)
    return np.clip(img.astype(np.float64) * factor, 0, 255).astype(np.uint8)


def contrast(img, factor):
    """Scale channel values around the image mean (factor < 1 flattens)."""
    img = _check_img(img)
    f = img.astype(np.float64)
    return np.clip((f - f.mean()) * factor + f.mean(), 0, 255).astype(np.uint8)


def saturation(img, factor):
    """Scale colour saturation around per-pixel luminance (factor 0 = grey)."""
    img = _check_img(img)
    f = img.astype(np.float64)
    lum = (0.299 * f[..., 0] + 0.587 * f[..., 1] + 0.114 * f[..., 2])[..., None]
    return np.clip((f - lum) * factor + lum, 0, 255).astype(np.uint8)


def gaussian_noise(img, sigma, seed=0):
    """Add zero-mean Gaussian noise with std `sigma` (0-255 units)."""
    img = _check_img(img)
    rng = np.random.default_rng(seed)
    noisy = img.astype(np.float64) + rng.normal(0.0, sigma, size=img.shape)
    return np.clip(noisy, 0, 255).astype(np.uint8)


def gaussian_blur(img, sigma):
    """Gaussian blur with std `sigma` pixels (per channel)."""
    img = _check_img(img)
    out = np.empty_like(img)
    for c in range(3):
        out[..., c] = ndimage.gaussian_filter(img[..., c].astype(np.float64),
                                              sigma=sigma)
    return np.clip(out, 0, 255).astype(np.uint8)


def jpeg_artefacts(img, quality):
    """Real JPEG round-trip at the given quality (PIL encode + decode)."""
    from PIL import Image

    img = _check_img(img)
    buf = BytesIO()
    Image.fromarray(img).save(buf, format="JPEG", quality=int(quality))
    buf.seek(0)
    return np.asarray(Image.open(buf).convert("RGB"))


def apply_corruption(img, name, severity):
    """Dispatch by corruption name; severity must be in CORRUPTIONS[name]."""
    if name not in CORRUPTIONS:
        raise ValueError(f"unknown corruption {name!r}; expected one of {sorted(CORRUPTIONS)}")
    if severity not in CORRUPTIONS[name]:
        raise ValueError(f"severity {severity!r} not in {CORRUPTIONS[name]} for {name!r}")
    fn = {"brightness": brightness, "contrast": contrast,
          "saturation": saturation, "gaussian_noise": gaussian_noise,
          "gaussian_blur": gaussian_blur, "jpeg": jpeg_artefacts}[name]
    return fn(img, severity)


def run_image_corruption_experiment(*args, **kwargs):
    """Placeholder runner: always reports BLOCKED (see module docstring).

    Returns a status dict; it never fabricates corruption results.
    """
    return dict(
        status="BLOCKED",
        reason=("No raw histology images are reachable: local workspace "
                "holds only embeddings + manifest.csv, and Drive holds "
                "the raw dataset only as split archive parts "
                "(NCT-CRC-HE-100K.part08...), not extracted images. "
                "Downloading/extracting the ~15 GB dataset is out of scope."),
        needed=("Extracted raw tiles locally (or a representative sample, "
                "e.g. 2,000 val tiles), plus a phikon2 embedding "
                "extractor, to re-embed corrupted tiles and score them "
                "with drift.py."),
        pipeline_ready=True,
        corruptions={k: list(v) for k, v in CORRUPTIONS.items()},
    )
