"""Embedding cache: in-memory dict + on-disk npz, keyed by image_id.

Miss path = load one embedding from the on-disk npz store (the
realistic repeat-query path: the embedding was computed once by the
backbone and persisted). Hit path = dict lookup. The cache never
recomputes a backbone embedding; it only avoids re-reading / re-fetching
one that was already served.
"""
import os
from pathlib import Path

import numpy as np


class EmbeddingCache:
    """Fixed-capacity FIFO cache (dict + insertion order list)."""

    def __init__(self, capacity=10000):
        self.capacity = capacity
        self._store = {}
        self._order = []

    def __len__(self):
        return len(self._store)

    def get(self, image_id):
        return self._store.get(image_id)

    def put(self, image_id, embedding):
        if image_id in self._store:
            self._store[image_id] = np.asarray(embedding, dtype=np.float32)
            return
        if len(self._store) >= self.capacity:
            oldest = self._order.pop(0)
            self._store.pop(oldest, None)
        self._store[image_id] = np.asarray(embedding, dtype=np.float32)
        self._order.append(image_id)

    def get_many(self, image_ids):
        """Returns (embeddings (N, D) float32, hit_mask (N,) bool)."""
        hits = [self._store.get(i) for i in image_ids]
        mask = np.array([h is not None for h in hits], dtype=bool)
        if mask.all():
            return np.stack(hits).astype(np.float32), mask
        return None, mask

    def memory_bytes(self):
        """Approximate resident cost: embeddings + dict overhead estimate."""
        emb = sum(v.nbytes for v in self._store.values())
        overhead = len(self._store) * 120  # dict entry + id string, estimate
        return emb + overhead


class DiskEmbeddingStore:
    """On-disk npz store: image_id -> embedding. One file, mmap-friendly.

    Written once (build), read per miss. Keys are stored as a string
    array; lookups use a lazily built index dict.
    """

    def __init__(self, path):
        self.path = Path(path)
        self._index = None
        self._data = None

    def build(self, image_ids, X):
        ids = np.asarray(image_ids)
        X = np.asarray(X, dtype=np.float32)
        order = np.argsort(ids)
        np.savez_compressed(self.path, ids=ids[order], X=X[order])
        self._index = None
        self._data = None
        return self

    def _load(self):
        if self._data is None:
            d = np.load(self.path, allow_pickle=False)
            self._data = d["X"]
            self._index = {i: j for j, i in enumerate(d["ids"])}
        return self._data, self._index

    def get(self, image_id):
        X, idx = self._load()
        j = idx.get(image_id)
        return None if j is None else X[j]

    def get_many(self, image_ids):
        X, idx = self._load()
        rows = [idx.get(i) for i in image_ids]
        if any(r is None for r in rows):
            return None
        return X[np.array(rows)]
