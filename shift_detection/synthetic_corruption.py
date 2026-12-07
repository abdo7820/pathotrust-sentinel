"""SYNTHETIC EMBEDDING-LEVEL PROXY corruptions -- NOT image corruption.

These transforms perturb embeddings directly to probe how sensitive the
drift metrics are to generic embedding-space distortion. They are a
clearly-labelled proxy: they do NOT simulate what a stain change, a
scanner change, or JPEG artefacts do to a real histology tile, and they
must never be presented as image-corruption results. The real
image-corruption experiment is BLOCKED (no raw images reachable; see
image_corruption.py).

Corruption kinds (all seeded, deterministic given seed):
  gaussian_noise : add N(0, (sigma * per-dim train std)^2) per dimension.
  norm_scale     : multiply every embedding norm by `factor`.
  mean_shift     : add `strength` * per-dim train std along one fixed
                   random unit direction (same direction for all samples).
  dim_dropout    : zero a random `frac` of dimensions (same mask for all
                   samples in a call).
"""
import numpy as np

KINDS = ("gaussian_noise", "norm_scale", "mean_shift", "dim_dropout")


def corrupt_embeddings(X, kind, strength, seed=0, ref_std=None):
    """Return a corrupted copy of embedding matrix X.

    strength meaning per kind:
      gaussian_noise: sigma in units of per-dim ref std (needs ref_std).
      norm_scale:     multiplicative factor on the norm (e.g. 0.5, 2.0).
      mean_shift:     shift length in units of per-dim ref std (needs ref_std).
      dim_dropout:    fraction of dimensions zeroed, in [0, 1).
    """
    if kind not in KINDS:
        raise ValueError(f"unknown corruption kind {kind!r}; expected one of {KINDS}")
    X = np.asarray(X, dtype=np.float64)
    rng = np.random.default_rng(seed)
    if kind == "gaussian_noise":
        if ref_std is None:
            raise ValueError("gaussian_noise needs ref_std (per-dim train std)")
        return X + rng.normal(0.0, 1.0, size=X.shape) * (strength * ref_std)
    if kind == "norm_scale":
        if strength <= 0:
            raise ValueError("norm_scale factor must be > 0")
        return X * strength
    if kind == "mean_shift":
        if ref_std is None:
            raise ValueError("mean_shift needs ref_std (per-dim train std)")
        direction = rng.normal(size=X.shape[1])
        direction /= np.linalg.norm(direction)
        return X + strength * ref_std * direction
    if kind == "dim_dropout":
        if not (0.0 <= strength < 1.0):
            raise ValueError("dim_dropout frac must be in [0, 1)")
        mask = rng.random(X.shape[1]) >= strength
        return X * mask
    raise AssertionError("unreachable")
