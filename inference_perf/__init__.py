"""Inference Performance Optimization (#9) for PathoTrust V3.

CPU-only profiling of the embedding -> report path, using staged
phikon2 embeddings + the v2 modules (read-only reuse) + REPRODUCTION
MLP heads retrained with the documented recipe. No frozen .pkl model
is ever loaded. CRC-VAL is used only for frozen equivalence checks,
never for tuning or selection.

Modules:
  timing      -- perf_counter helpers + mean/p50/p95 summaries
  fast_knn    -- exact matmul KNN, faiss FlatIP/HNSW, BallTree wrappers
  cache       -- in-memory + on-disk (npz) embedding cache keyed by image_id
  fast_signals-- fused single-pass signal computation (same maths as v2/#2)
  run_bench   -- end-to-end benchmark runner (writes results/benchmark.json)
"""
