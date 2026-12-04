# v111_residual_soft_guard

Preserve original80/120/140 continuous iterations and 0/17/41 seeds. Initial projection rounds=2. Restart if any hard failure, input proxy exceeds twice its existing floor, or actual soft count above the existing unavoidable estimate exceeds 0.0 of potential constraints. This extends the existing heuristic unavoidable-count estimate; it is not a guaranteed reference-cost bound. Actual hard checks unchanged. Isolated Clarabel0.11.1 QDLDL, tight1e-9 tolerances. No training or public-data development.

## Files

- my_optimizer.py: single official entry.
- CONFIG.json: immutable restart, projection and backend settings.
- CHECKPOINTS.json: shared v020 weights.
- runtime.py/legalize.py (v111): private binding, explicit residual restart and coordinate-free search diagnostics.
- DESIGN.md: design, gates and limitations.
- runs/: ignored generated layouts.

- INTERNAL_EVIDENCE.json：本候选全部内部比较摘要、原SHA及证据路径。
