"""Near-duplicate detection on Phikon-v2 embeddings (never raw pixels).

Rationale: the identifiers carry no slide key (see identifiers.py), so the
only empirical check for same-slide / same-region tiles leaking across
the image-level train/val/calib split is content similarity. Two tiles
cropped from the same slide region have near-identical Phikon-v2
embeddings (cosine -> 1.0); tiles from different slides/classes sit far
lower. The search is EXACT (block-wise dense matmul), not approximate:
with 107,180 images the full 107,180 x 107,180 cosine matrix is computed
in row blocks, so no near-duplicate pair above threshold can be missed
by an ANN index.

Threshold ladder (justification):
  cosine > 0.99   -- near-duplicate: same tissue region, possibly a
                     re-crop / shift / stain jitter of the same tile.
  cosine > 0.995  -- stronger near-duplicate.
  cosine > 0.999  -- essentially the same tile.
  cosine > 0.9999 -- exact duplicate in embedding space; cross-checked
                     against the M1 md5 result (0 exact-duplicate files).
Distinct tiles of the same tissue class typically score well below 0.99
(the per-image max-similarity distribution is reported, so the reader
can see where the bulk of the data sits relative to the ladder).
"""

import numpy as np

# Ladder of cosine thresholds; the lowest rung is the reporting threshold.
THRESHOLD_LADDER = (0.99, 0.995, 0.999, 0.9999)


def load_shards(train_dir, crcval_dir):
    """Load Phikon-v2 embedding shards exactly as features.py wrote them.

    Shard format (torch.save dict): embeddings (float32 tensor, N x 1024),
    labels (list[str]), image_ids (list[str]), model_id, prep_version.
    Loading uses torch.load(weights_only=True) -- no arbitrary code
    execution, no pickle of model objects. Returns (X, labels, ids,
    provenance) where X is a float32 ndarray, labels/ids are str arrays,
    and provenance records per-directory shard counts and model ids.
    """
    import torch
    from pathlib import Path

    X_parts, labels, ids = [], [], []
    provenance = {}
    for split, d in (("train", train_dir), ("crcval", crcval_dir)):
        files = sorted(Path(d).glob("shard_*.pt"))
        if not files:
            raise FileNotFoundError(f"no shard_*.pt files in {d}")
        model_ids, prep_versions = set(), set()
        n = 0
        for f in files:
            shard = torch.load(str(f), map_location="cpu", weights_only=True)
            emb = shard["embeddings"]
            if emb.ndim != 2 or emb.shape[1] != 1024:
                raise ValueError(f"{f}: unexpected embedding shape {tuple(emb.shape)}")
            X_parts.append(emb.numpy().astype(np.float32))
            labels.extend(shard["labels"])
            ids.extend(shard["image_ids"])
            model_ids.add(shard.get("model_id"))
            prep_versions.add(shard.get("prep_version"))
            n += len(shard["image_ids"])
        provenance[split] = {
            "n_shards": len(files),
            "n_images": n,
            "model_id": sorted(str(m) for m in model_ids),
            "prep_version": sorted(str(p) for p in prep_versions),
        }
    X = np.concatenate(X_parts, axis=0)
    if not np.isfinite(X).all():
        raise ValueError("non-finite values in loaded embeddings")
    return X, np.array(labels), np.array(ids), provenance


def l2_normalize(X):
    """Row-wise L2 normalisation (float32). Raises on zero-norm rows."""
    norms = np.linalg.norm(X, axis=1)
    if (norms == 0).any():
        raise ValueError("zero-norm embedding row(s)")
    return (X / norms[:, None]).astype(np.float32)


def find_near_duplicate_pairs(X_norm, threshold=0.99, block=2048):
    """Exact block-wise cosine search.

    Returns (pairs, max_sim):
      pairs: list of (i, j, sim) with i < j, sim > threshold, sorted by
             sim descending. Every unordered pair is reported once.
      max_sim: float32 array, per-image maximum cosine to any OTHER image.
    Deterministic: pure float32 matmul, no randomness, no sampling.
    """
    n = X_norm.shape[0]
    max_sim = np.full(n, -np.inf, dtype=np.float32)
    pairs = []
    for start in range(0, n, block):
        stop = min(start + block, n)
        S = X_norm[start:stop] @ X_norm.T  # (block, n) float32
        # Exclude self-similarity on the diagonal block.
        rows = np.arange(start, stop)
        S[np.arange(stop - start), rows] = -np.inf
        # Per-row max over this block.
        block_max = S.max(axis=1)
        max_sim[start:stop] = np.maximum(max_sim[start:stop], block_max)
        # Pairs above threshold, i < j only (each unordered pair once).
        ii, jj = np.where(S > threshold)
        keep = jj > (ii + start)
        for a, b in zip(ii[keep], jj[keep]):
            pairs.append((int(a + start), int(b), float(S[a, b])))
        del S
    pairs.sort(key=lambda t: -t[2])
    return pairs, max_sim


def summarize_max_sim(max_sim):
    """Distribution of each image's nearest-neighbour cosine similarity."""
    return {
        "n": int(len(max_sim)),
        "percentiles": {
            f"p{p}": round(float(np.percentile(max_sim, p)), 4)
            for p in (50, 90, 95, 99, 99.9, 100)
        },
        "mean": round(float(max_sim.mean()), 4),
        "frac_gt_0.99": round(float((max_sim > 0.99).mean()), 6),
        "frac_gt_0.999": round(float((max_sim > 0.999).mean()), 6),
        "n_gt_0.99": int((max_sim > 0.99).sum()),
        "n_gt_0.999": int((max_sim > 0.999).sum()),
    }


def threshold_counts(pairs, ladder=THRESHOLD_LADDER):
    """Number of pairs above each ladder rung (pairs were collected at
    the lowest rung, so counts are nested)."""
    return {f"> {t}": sum(1 for _, _, s in pairs if s > t) for t in ladder}


def classify_pairs_by_split(pairs, splits):
    """Count near-duplicate pairs by unordered split pair, e.g.
    ('train','val') vs ('train','train') vs ('crcval','train').

    A cross-split pair is the leakage signal; a within-split pair is
    duplication inside one split (wasteful but not leakage).
    """
    from collections import Counter

    counts = Counter()
    images_involved = {}
    for i, j, _ in pairs:
        key = tuple(sorted((splits[i], splits[j])))
        counts[key] += 1
        images_involved.setdefault(key, set()).update((i, j))
    return {
        "pair_counts": {f"{a} x {b}": int(v) for (a, b), v in sorted(counts.items())},
        "images_involved": {f"{a} x {b}": len(v) for (a, b), v in sorted(images_involved.items())},
        "n_cross_split_pairs": int(sum(v for (a, b), v in counts.items() if a != b)),
        "n_within_split_pairs": int(sum(v for (a, b), v in counts.items() if a == b)),
    }
