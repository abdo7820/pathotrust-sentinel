"""Histology comparison runner — PathoTrust v3, improvement #6.

STATUS: NOT RUN — BLOCKED (see ``PROTOCOL.md``).

This script is the ready-to-run skeleton for the real comparison. It
first calls ``check_histology_prerequisites()`` and STOPS with a clear
BLOCKED message if raw tiles or the Phikon-v2 backbone are missing. It
never fabricates heatmaps or faithfulness numbers.

Run:  venv/bin/python -m explainability.run_histology_protocol
       (from workspace/medtrust-v3/)
"""
import json
import sys
from pathlib import Path

from explainability.protocol import check_histology_prerequisites, select_samples

HERE = Path(__file__).resolve().parent


def main():
    print("PathoTrust v3 #6 — histology explainability comparison")
    print("=" * 60)
    status = check_histology_prerequisites()
    print(json.dumps(status, indent=2))
    if status["status"] == "BLOCKED":
        print("\nBLOCKED — the histology comparison cannot run.")
        print("Unblocking requirements (see PROTOCOL.md §1):")
        for m in status["missing"]:
            print(f"  - {m}")
        print("\nWhat CAN run now: sample selection from stored logits.")
        sel = select_samples(n_per_stratum=10)
        out = HERE / "results" / "histology_sample_selection.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(sel, indent=2))
        print(f"Sample selection written to {out} "
              f"(val incorrect available: "
              f"{sel['splits']['val']['strata']['incorrect']['available']}, "
              f"CRC-VAL incorrect available: "
              f"{sel['splits']['crcval']['strata']['incorrect']['available']})")
        print("No heatmap or faithfulness number was computed.")
        return 1

    # ---- Everything below runs ONLY when prerequisites are READY. ----
    # (Not reachable as of 2026-12-07; kept as the executable protocol.)
    print("\nPrerequisites READY — running the comparison per PROTOCOL.md.")
    print("TODO (execute when unblocked):")
    print("  1. Load Phikon-v2 backbone + frozen v2/v3 head; build predict_fn")
    print("     over uint8 batches (same interface as v2 explain.py).")
    print("  2. For each selected sample: IG (50 steps), patch occlusion")
    print("     (patch 32, stride 16), attention attribution; deletion /")
    print("     insertion + random baseline; stability under noise.")
    print("  3. Aggregate per stratum (correct/incorrect x confidence band")
    print("     x split) with saturation diagnosis on every sample.")
    print("  4. Write results to explainability/results/histology.json")
    print("     and update the #6 report with REAL numbers.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
