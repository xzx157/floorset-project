# v148_single17_gate06

Combine direct L-BFGS-B, skipped zero-budget work, seed17-only extra quality search with complete17/41 hard-feasibility recovery, and {"exact_gate": 0.06}. Keep full continuous iterations, full position QP, sweep, contact repair, ECBL and final validation. No training or weight change. All policy choices use internal data before frozen public acceptance; fixed v057 +5% layout and lower overall timed Cost gates apply.

## Files

- my_optimizer.py: official input/output entry.
- CONFIG.json: combined fixed policies.
- CHECKPOINTS.json: unchanged original weights.
- DESIGN.md: method and limitations.
- runs/: local generated evidence, Git ignored.
- runtime.py: combines private legalizer and geometry graphs.
