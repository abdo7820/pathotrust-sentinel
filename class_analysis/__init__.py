"""Class-Specific Error Analysis -- improvement #8 of the PathoTrust v3 program.

Uses only the stored REPRODUCTION artifacts (5-seed logits, 7 signals,
V3 thresholds from trust_engine_v3/results/) plus the staged phikon2
embeddings. No model .pkl is ever loaded; no retraining; CRC-VAL is
frozen reporting only (never tuned/selected on).

Caveat carried on every val-based number (#1): val metrics are
optimistic -- image-level split almost certainly mixes same-slide tiles
across train/val/calib (100K tiles from only 86 slides, no slide key).
Only CRC-VAL is a clean generalisation estimate.
"""
