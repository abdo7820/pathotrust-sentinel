# Inference Performance Optimization — PathoTrust V3 (#9)

Date: 2026-12-07. Status: DONE. Code + tests: `workspace/medtrust-v3/inference_perf/`.
Results: `workspace/medtrust-v3/inference_perf/results/benchmark.json`,
`nn_rerun.json`, `stage_decomp.json`, `batch_rerun.json`. Tests: 12/12 pass.

**Headline.** The embedding→report path is KNN-bound for single samples
and Mahalanobis-bound for batches — not classifier-bound. Two exact,
prediction-preserving changes cut the batched decision path **7.4×**
(18.27 → 2.48 ms/sample at B=1024); adding verified-approximate HNSW
KNN cuts it **21.3×** (→ 0.86 ms/sample). Single-sample report drops
**349 → 7.2 ms (46.8×)** with identical decisions on all 100 samples
checked. The exact fast path has **0 decision flips on val 2000**;
HNSW(efSearch=128) has **0 flips on val 2000 and 2/1000 on a CRC-VAL
subset** (frozen check only).

**Caveat carried from #1:** val metrics are optimistic (image-level
split over 86 slides; slide disjointness unprovable). All val-based
numbers below carry that caveat; CRC-VAL numbers are the clean estimate.
CRC-VAL was used only for frozen equivalence/decision-flip checks,
never for tuning or selection.

## 0. What was measured, and how

- **Path profiled:** staged phikon2 embedding (1024-d) → classifier
  logits → temperature → 7 trust signals → V3 decision rule. The v2
  modules were reused read-only (`space-build/medtrust/`); the head is
  ONE REPRODUCTION MLP (seed 0, documented recipe (512,)/alpha 1e-3/
  early-stopping/balanced, fitted here in 140–150 s). The 5-seed
  ensemble was NOT retrained (that cost 1,555.4 s in #2); ensemble
  signal maths was timed on the SAVED 5-seed logits
  (`trust_engine_v3/results/logits.npz`), and per-member classifier
  cost was measured on seed 0 and multiplied (identical architecture).
  Where a 5-member call was needed for timing, the same fitted head
  was called 5× and labelled "proxy".
- **Hardware:** this VM — AMD EPYC 9D25, 4 vCPUs visible / ~1.5 shared
  CPUs, ~6 GB RAM (7 GB total, 5 GB available at run start), no GPU.
  Python 3.12.3, numpy 2.5.5, scikit-learn 1.9.1, scipy 1.18.1,
  torch 2.15.0+cpu, faiss-cpu 1.16.1 (installed for this step only).
- **Method:** `time.perf_counter`, warm-up runs discarded, n=5 repeats
  of 20-sample loops for single-sample stages (n=50 for NN single
  queries), n=5 for batches, n=10/50 for cache. Mean/p50/p95 reported.
- **Equivalence rule:** every optimisation ships with a measured
  decision comparison (same thresholds from `decide.json`, frozen).
  Anything that changes a decision is reported as flips, never hidden.

## 1. Per-stage latencies (CPU, warm state)

### 1.1 Single sample (val, n=5 runs × 20 samples)

| Stage | mean | p50 | p95 | Share of 349 ms report |
|---|---|---|---|---|
| MLP logits, 1 member | 0.47 ms | 0.38 | 0.74 | 0.1% |
| MLP logits, 5 members (proxy) | 4.04 ms | 4.65 | 4.81 | 1.2% |
| Signals from 5-seed logits, fused | 0.85 ms | 0.22 | 2.85 | 0.2% |
| Signals from 5-seed logits, original (#2 code) | 0.86 ms | 0.26 | 2.75 | 0.2% |
| **KNN, sklearn brute-force (v2)** | **321.26 ms** | 322.28 | 332.97 | **92%** |
| KNN, exact matmul (this step) | 20.07 ms | 19.97 | 20.73 | — |
| KNN, faiss FlatIP (exact) | 43.40 ms | 43.81 | 49.88 | — |
| KNN, faiss HNSW ef=64 (IP metric, rerun) | 0.11 ms | — | 0.13 | — |
| Mahalanobis, v2 einsum | 15.29 ms | 15.23 | 15.79 | 4.4% |
| Mahalanobis, batched einsum | 14.78 ms | 14.78 | 14.87 | — |
| **Full engine report, 1 member (v2 path)** | **349.29 ms** | 350.67 | 357.08 | 100% |
| Full report, 5 members (est: 1-member + 4× logits) | 351.2 ms | — | — | — |

Reproduces the v2 figure (200 reports in 79.7 s ≈ 0.4 s/report):
the single-sample report is 349 ms here, of which **KNN alone is
321 ms (92%)**. The classifier and all logit-side signals together
are under 5 ms. Fusing the signal computation saves nothing
measurable (0.85 vs 0.86 ms) — the redundant ops in #2's signal code
are microseconds against a 9-class softmax; the fusion is kept only
because it is simpler, not because it is faster.

### 1.2 Stage decomposition at batch sizes (decomp run, n=5)

| B | Maha v2 einsum | Maha batched einsum | **Maha BLAS** | KNN matmul | Fused signals |
|---|---|---|---|---|---|
| 32 | 471.8 ms | 496.4 ms | **17.2 ms** | 102.5 ms | 0.26 ms |
| 128 | 1,889.1 ms | 1,898.4 ms | **79.1 ms** | 318.7 ms | 13.3 ms* |
| 1024 | 15,701.8 ms | 14,911.5 ms | **498.8 ms** | 1,880.2 ms | 1.8 ms |

\* Noisy single measurement (p95 51.8 ms); the other two rows put
fused signals at ≤2 ms. BLAS Mahalanobis is 24–31× faster than the
einsum form at every batch size, with max relative deviation ~1e-15
vs v2 (exact up to float64 rounding). The einsum form is a plain C
loop; the BLAS form (`(X−μ) @ P`, one dgemm per class) is what the
hardware is actually good at.

## 2. Bottleneck verdict

- **Single sample: KNN, by a factor of 20.** sklearn's per-query
  `kneighbors` costs 321 ms; everything else combined is ~28 ms.
- **Batched: Mahalanobis, not KNN.** At B=1024 the original path
  takes 18.7 s, of which Mahalanobis einsum is 15.7 s (84%) and
  sklearn KNN ≈ 2–3 s. The batched-einsum rewrite does not help
  (14.9 s) — the cost is the einsum itself, not the Python loop.
  After the BLAS fix, KNN matmul (1.9 s at B=1024) becomes the
  largest remaining exact cost, and HNSW removes even that.
- **Neither the classifier nor the signal maths is ever the
  bottleneck** at any batch size on this hardware.

## 3. Batch inference

Full decision path (5-member proxy logits + 7 signals + decide),
val, n=5 repeats. "Fast BLAS" = exact matmul KNN + BLAS Mahalanobis
+ fused signals. "Fast HNSW" = faiss HNSW(efSearch=128) KNN + the
same BLAS Maha path.

| Batch | Original (ms/sample) | Fast BLAS (ms/sample) | Speedup | Fast HNSW (ms/sample) | Speedup |
|---|---|---|---|---|---|
| 32 | 31.91 | 3.87 | 8.25× | 4.95 | 6.45× |
| 128 | 21.87 | 3.28 | 6.66× | 1.92 | 11.37× |
| 512 | 18.23 | 2.28 | 8.00× | 1.06 | 17.28× |
| 1024 | 18.27 (18.71 s total, p50 18.79 s, p95 19.19 s) | 2.48 (2.54 s, p50 2.50, p95 2.87) | **7.37×** | **0.86** (0.88 s, p50 0.88, p95 0.99) | **21.30×** |

Why batching alone helps so little (31.9 → 18.3 ms/sample from B=32
to B=1024 in the original path, rerun numbers): both dominant stages are linear in
the number of queries — batching only amortises sklearn call overhead
and improves BLAS efficiency; it cannot remove the O(N·80k·1024)
KNN work or the O(N·9·1024²) Mahalanobis work. The speedups above
come from removing work (BLAS Maha, vectorised KNN) and, for HNSW,
from approximating it — not from batching per se.

**Largest batch:** B=8192 (fast path) completed in 136.5 s
(16.66 ms/sample with the einsum Maha still in that path) with peak
RSS 4.53 GB — unchanged from before the batch section, i.e. the
batch itself added no measurable resident memory when KNN is
chunked at 512 queries (chunked similarity block: 512×79,994
float32 ≈ 164 MB). Batch size is **not** RAM-limited up to 8192 on
this VM. The resident cost is the fitted state, not the batch:
train embeddings float32 327 MB + float64 copy for Mahalanobis
655 MB + normalised copy 327 MB + faiss index ≈ 327 MB, plus
Ledoit-Wolf temporaries that pushed peak RSS to 4.53 GB during the
Mahalanobis fit (see §5). Larger batches than 8192 were not tested.

## 4. Embedding caching

Cache keyed by `image_id`: in-memory dict (FIFO, capacity 10,000)
+ on-disk npz store (`results/cache_store.npz`, built from 2,000 val
embeddings). A hit never recomputes a backbone embedding; it only
avoids re-reading one already served.

| Operation | mean | p50 | p95 |
|---|---|---|---|
| Memory hit, single | 0.0004 ms (0.4 µs) | 0.0004 | 0.0006 |
| Memory hit, batch of 128 | 0.166 ms total (1.3 µs/entry) | 0.161 | 0.184 |
| Disk miss, store already loaded | 0.0008 ms | 0.0008 | 0.0010 |
| Disk miss, cold (fresh process, incl. np.load of 7.6 MB compressed npz) | 60.2 ms | 60.0 | 61.2 |

Memory cost: 4,216 B/entry → **≈ 422 MB for 100k entries** (4,096 B
embedding + ~120 B dict overhead). Disk store: 7.6 MB per 2,000
entries (≈ 381 MB for 100k, compressed). Verdict: caching is worth
it only for repeat queries — a cold disk miss (60 ms) is cheaper
than a backbone forward pass is expected to be (blocked, §7), but a
memory hit is 5 orders of magnitude cheaper than either. Keep the
cache in front of the backbone, not in front of the decision path:
the decision path itself is 0.86–7.2 ms, so caching *decisions*
saves at most that, while caching *embeddings* saves a backbone
pass. Cache invalidation: embeddings are immutable for a fixed
backbone version; key the store by (backbone, version, image_id)
and drop it on any backbone change.

## 5. Efficient NN search (faiss-cpu 1.16.1)

Reference: exact sklearn brute-force cosine KNN(k=10) on 79,994
train embeddings. Queries: 1,000 val + 1,000 CRC-VAL (frozen check).
Decision flips = V3 category changes when only the KNN score is
replaced (frozen thresholds). "Max dev" = max |score − exact|.

| Method | Fit | Single query | Batch (per query) | Recall@10 val / CRC-VAL | Max dev val / CRC-VAL | Flips val / CRC-VAL (per 1,000) |
|---|---|---|---|---|---|---|
| sklearn brute-force (v2) | 0.17 s | 321.26 ms | — | 1.0000 / 1.0000 (ref) | — | — (ref) |
| Exact matmul | 0.11 s | 21.79 ms | 1.92 ms | 1.0000 / 1.0000 | 4.8e-07 / 3.6e-07 | **0 / 0** |
| faiss FlatIP (exact) | 0.56 s | 35.88 ms | 6.25 ms | 1.0000 / 1.0000 | 7.7e-07 / 9.5e-07 | **0 / 0** |
| faiss HNSW ef=16 | 32.6 s | 0.077 ms | 0.079 ms | 0.9887 / 0.8555 | 0.39 / 0.24 | 1 / 14 |
| faiss HNSW ef=64 | 33.6 s | 0.114 ms | 0.159 ms | 0.9990 / 0.9709 | 0.38 / 0.13 | 1 / 3 |
| faiss HNSW ef=128 | 33.1 s | 0.184 ms | 0.256 ms | 1.0000 / 0.9873 | 8.3e-07 / 0.13 | **0 / 2** |

Notes:

- **Exact matmul is the recommended exact replacement**: 15× faster
  single-query than sklearn (321 → 22 ms), 0 flips on both splits,
  fit is just L2-normalisation (0.11 s), no new dependency. faiss
  FlatIP is also exact but slower than the matmul on this CPU
  (35.9 ms single, 6.25 ms/query batched vs 1.92) — faiss's per-call
  overhead dominates at these sizes; do not adopt it for exact search.
- **sklearn BallTree/KDTree are NOT valid for cosine**: sklearn
  raises `ValueError: Metric 'cosine' not valid` for `ball_tree`
  (and KDTree likewise). Recorded in code and in a test; do not retry.
- **HNSW verdict: efSearch=128 is acceptable, ef=16/64 are not.**
  Recall@10 alone is misleading — see the bug below. What matters is
  the 10th-neighbour distance: a single missed 10th neighbour can
  move the score by up to 0.39, and on CRC-VAL (shifted) that flips
  14/1,000 decisions at ef=16 and 3/1,000 at ef=64. At ef=128 the val
  flips are 0 and CRC-VAL flips are 2/1,000 (0.2%), with val recall
  1.0000 and max val deviation 8.3e-07. HNSW also costs a 33 s
  one-off build and ~327 MB index. Use it only for the batched /
  high-throughput path, behind a config flag, with the flip rate
  re-measured on every index rebuild.
- **Bug caught by the flip check (worth recording).** The first HNSW
  run built `IndexHNSWFlat` with faiss's default metric, **L2**,
  and treated the returned distances as similarities. Recall@10
  still looked excellent (0.9990) — L2 ranking on normalised vectors
  nearly equals cosine ranking — but the 10th-neighbour scores were
  garbage (max dev 0.91) and **973/1,000 val decisions flipped**.
  The fix (`METRIC_INNER_PRODUCT`) is in `fast_knn.py`, the test now
  asserts score agreement as well as recall, and the rerun numbers
  in the table above are the corrected ones. Lesson: for a
  thresholded score, verify the *score*, not just the neighbour set.

## 6. Cold-start vs warm

| Component | Time |
|---|---|
| Load all embedding shards (422 MB, 53 shards) | 4.1 s |
| KNN fit (sklearn, stores references) | 0.17 s |
| Mahalanobis fit (Ledoit-Wolf, train float64) | 32–39 s (38.8 s main run, 31.7 s decomp run) |
| Temperature fit (calib logits) | 0.04 s |
| MLP head fit, 1 seed (REPRODUCTION) | 140–150 s |
| MLP ensemble fit, 5 seeds | 1,555.4 s (recorded in #2, not repeated) |
| faiss HNSW build (if used) | ~33 s |
| **Cold start, single head** | **≈ 193 s (~3.2 min)** |
| **Cold start, 5-seed ensemble** | **≈ 1,598 s (~27 min)** |
| Warm steady state, single report (original) | 349 ms |
| Warm steady state, single report (optimised, §8 R1+R2+R4) | 7.2 ms (p50 6.5, p95 9.2) |
| Warm steady state, batched (original, B=1024) | 18.27 ms/sample |
| Warm steady state, batched (optimised HNSW, B=1024) | 0.86 ms/sample |

What dominates cold start is **head fitting** (78% of the single-head
budget, 97% of the ensemble budget), then the Mahalanobis fit. The
first-request latency the v2 FastAPI service showed (20,885.7 ms
including bundle load) is a different, much smaller budget — it loads
a frozen bundle instead of fitting anything. For serving, cold start
is a deployment problem (pre-fit once, ship the fitted state), not a
per-request problem: nothing in the warm path refits anything. Note
the Mahalanobis fit's peak RSS (4.53 GB) — the Ledoit-Wolf fit on a
float64 copy of train is the most memory-hungry cold-start step;
fitting it on float32 halves that copy (equivalence of a float32
Maha fit was NOT verified here — see §8 R6).

## 7. Blocked parts + measurement protocols

These could not be run on this VM. Nothing below is a measured
result; each item states what is blocked and the exact protocol for
running it later (Colab / GPU machine / the frozen bundle).

### 7.1 Image preprocessing + Phikon-v2 feature extraction — BLOCKED
No raw tiles are reachable from this VM (Drive holds only the ~15 GB
split archive parts, per #6; the staged data is embeddings only),
and the backbone was deliberately not downloaded. Protocol (Colab,
GPU): (a) time `AutoImageProcessor` + resize/normalise for 1 image
and for a batch of 32/128, CPU vs GPU; (b) time `AutoModel`
forward (CLS token) per image and per batch, warm, n≥20; (c) report
ms/image at each batch size and the preprocessing share of the
end-to-end latency; (d) verify the produced embedding equals a staged
shard embedding for the same image_id (max abs dev) before trusting
any timing. Expected dominant cost: the ViT forward pass, not the
preprocessing.

### 7.2 GPU vs CPU comparison — BLOCKED
No GPU on this VM (`torch.cuda.is_available()` is False). Protocol:
same benchmark scripts on a Colab T4/A100 (or any CUDA device):
rerun `run_bench.py` stages with the model/device switched, and the
matmul-KNN / BLAS-Maha stages in float32 on GPU; report per-stage
CPU vs GPU at B=1/32/128/1024. Prediction: KNN matmul and Maha BLAS
gain the most (both are GEMMs); the sklearn MLP head and the
temperature/signal maths gain little. Do not assume a GPU helps the
single-sample path — the 321 ms sklearn KNN is a CPU-library
overhead problem, already fixed on CPU by §8 R1.

### 7.3 End-to-end FastAPI latency with the real bundle — BLOCKED
Needs the frozen `.pkl` bundle, which must NEVER be plain-pickle
loaded (task constraint; the v2 `InferenceService` does
`pickle.load` on it). Protocol (owner of the bundle, in a sandbox
that may load it): start the v2 FastAPI app, warm it with ≥20
requests, then measure (a) cold first request incl. bundle load
(v2 recorded 20,885.7 ms — re-measure, do not cite as current);
(b) warm single-request p50/p95 over n≥100; (c) warm concurrent
load (e.g. 8 parallel clients) p50/p95 and throughput; (d) repeat
(a)–(c) with the optimised decision path (§8) swapped in behind the
same endpoint, keeping the backbone and bundle identical, and
confirm identical responses on a fixed request set. Report
end-to-end latency with the backbone included — the 7.2 ms / 0.86 ms
figures in this report are decision-path only and exclude the
backbone entirely.

### 7.4 Anything not measured
Backbone download size / load time, ONNX/TensorRT conversion gains,
and multi-worker / multi-process serving were not measured. No claim
is made about them.

## 8. Optimisation recommendations

All speedups below are measured on this VM (hardware §0). "Exact"
means 0 decision flips on the stated check; anything approximate
states its flip rate.

- **R1 — Replace sklearn KNN with exact matmul KNN (exact).**
  Pre-normalise the train embeddings once at fit time; score as
  `X_norm @ X_train_norm.T` with `argpartition` for the k-th
  neighbour. Single query 321 → 20 ms (16×); batched 1000 queries
  1.92 ms/query. **0 flips on val 1000 and CRC-VAL 1000.**
  Implementation: `fast_knn.ExactMatmulKNN`. Cost: one extra
  normalised float32 copy of train (327 MB). No new dependency.
- **R2 — Rewrite Mahalanobis as BLAS GEMMs (exact).**
  Replace the einsum `np.einsum("ij,jk,ik->i", ...)` (and the
  batched variant) with per-class `(X−μ_k) @ P` followed by a
  rowwise dot — same arithmetic, ~30× faster: 15.70 s → 0.50 s at
  B=1024, 1.89 s → 0.079 s at B=128. Max relative deviation vs v2
  ~1e-15. Implementation: `fast_signals.fast_mahalanobis_blas`.
  This is the single largest batched-path win.
- **R3 — Apply R1+R2 (+ fused signals) as the default decision
  path (exact).** Measured end-to-end: B=1024, 18.27 → 2.48
  ms/sample (**7.37×**); B=32, 31.91 → 3.87 ms/sample (8.25×).
  Equivalence: **0 category flips on val 2000** (max per-signal
  abs dev ≤ 1.1e-07, all float32 rounding; pred agreement 1.0).
  Implementation: `fast_signals.fast_batch_signals(maha_mode="blas")`.
- **R4 — For the high-throughput path only, use faiss HNSW
  (efSearch=128) KNN (approximate, verified).** On top of R3:
  B=1024, 2.48 → 0.86 ms/sample (**21.3× vs original**);
  single-query KNN 321 → 0.18 ms. Measured cost: recall@10
  1.0000 val / 0.9873 CRC-VAL, max score dev 8.3e-07 val /
  0.13 CRC-VAL, **0 flips val 2000, 2/1,000 CRC-VAL subset**.
  Conditions: build with `METRIC_INNER_PRODUCT` (§5 bug — never
  the L2 default); keep behind a config flag; re-measure the flip
  rate on every index rebuild; do NOT use efSearch 16/64
  (14 and 3 flips / 1,000 CRC-VAL). One-off build ~33 s, index
  ~327 MB. Implementation: `fast_knn.FaissHnswKNN`.
- **R5 — Single-sample serving: use R1+R2+R4 (approximate,
  verified).** Measured: 349 → 7.2 ms per report (46.8×; p50 6.5,
  p95 9.2 ms), decision agreement 1.0 on 100 val samples vs the
  original engine. The residual 7.2 ms is ~4 ms of 5-member MLP
  logits + ~2 ms of faiss/BLAS call overhead + signals; the
  backbone (blocked, §7.1) will dominate the real single-request
  latency once included.
- **R6 — Do NOT adopt without measuring (investigated, rejected or
  deferred):** (a) faiss FlatIP — exact but slower than matmul here
  (35.9 ms single vs 21.8); (b) sklearn BallTree/KDTree — invalid
  for cosine; (c) fused signal computation — saves ~0.01 ms, keep
  only for code simplicity; (d) float32 Mahalanobis fit — would
  halve the 655 MB float64 train copy and the 4.53 GB fit peak,
  but equivalence was not verified; measure before adopting.
- **R7 — Pruned decision rule (candidate, NOT a drop-in
  optimisation).** #7 showed confidence contributes nothing and
  energy is redundant given MI. Dropping conf/energy/Maha from the
  rule at the *frozen* thresholds (no refit) changes review rate
  val 3.35% → 2.42% and CRC-VAL 40.17% → 37.19%, with 114 val /
  389 CRC-VAL category flips — all 93 val / 214 CRC-VAL flips
  towards Reliable, 0 away from it — and still catches **10/10
  val and 380/380 CRC-VAL errors** in the frozen check. That is a
  behaviour change, not a speedup (the dropped signals cost ~0 ms
  after R2 anyway — Maha is 0.5 s per 1024). It needs threshold
  refitting on calib + a fresh frozen CRC-VAL evaluation before
  any deployment decision; do not ship it on this evidence alone.
  Val's 10 errors cannot resolve a safety claim either way.

## 9. Limitations

- All timings are this VM only (shared 1.5 CPUs, noisy neighbours
  possible); single-query matmul showed high variance in the rerun
  (mean 21.8 ms, p95 71.8 ms) vs the main run (mean 20.1, p95 20.7)
  — treat single-query figures as ±3×, batch figures as stable
  (n=5, p50/p95 within ~5%).
- The 5-member ensemble was never refit here; ensemble logits timing
  used the same head 5× (proxy) and saved logits. Per-member cost is
  identical by construction, but a real 5-member engine was not
  timed end to end.
- Batch measurements reuse the first B val embeddings (not random
  batches); batch composition does not affect these stages' cost.
- The HNSW flip rates (2/1,000 CRC-VAL at ef=128) are subset
  estimates; the full-CRC-VAL flip rate was not computed (that would
  be a full frozen evaluation, not a profiling check).
- No backbone, no GPU, no live serving measurements (§7) — the
  end-to-end latency a user experiences is still unknown and will
  be dominated by the backbone until §7.1 is measured.

## 10. Files

- `workspace/medtrust-v3/inference_perf/timing.py` — perf_counter
  helpers, mean/p50/p95 summaries.
- `workspace/medtrust-v3/inference_perf/fast_knn.py` —
  `ExactMatmulKNN`, `FaissFlatKNN`, `FaissHnswKNN`
  (METRIC_INNER_PRODUCT), `recall_at_k`.
- `workspace/medtrust-v3/inference_perf/cache.py` —
  `EmbeddingCache` (memory) + `DiskEmbeddingStore` (npz).
- `workspace/medtrust-v3/inference_perf/fast_signals.py` —
  `fused_logits_signals`, `fast_mahalanobis` (einsum),
  `fast_mahalanobis_blas`, `fast_batch_signals`.
- `workspace/medtrust-v3/inference_perf/run_bench.py` — main
  benchmark (stages, batches, NN comparison, cache, equivalence,
  pruned rule). `rerun_nn.py` — NN comparison after the HNSW
  metric fix. `rerun_batch.py` — BLAS/HNSW batch rerun + optimised
  single-sample path. `decomp.py` — per-stage batch decomposition.
- `workspace/medtrust-v3/inference_perf/tests/test_inference_perf.py`
  — **12/12 tests pass** (exact-KNN agreement, faiss agreement,
  HNSW recall *and* score agreement, fused-signal agreement, both
  Maha forms vs v2, cache hit/miss/eviction, disk roundtrip).
- `workspace/medtrust-v3/inference_perf/results/benchmark.json`,
  `nn_rerun.json`, `stage_decomp.json`, `batch_rerun.json`,
  `cache_store.npz` (2,000 val embeddings, benchmark artefact only).
- No files outside `inference_perf/` were modified except
  `PROGRESS.md` (#9 row) and this report. No frozen `.pkl` was loaded.
