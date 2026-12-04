# v104_gap_one_projection

Internal-only candidate; Clarabel0.11.1 QDLDL, original full continuous iterations and 0/17/41 recovery, v073 final geometry. Initial projection gap=1e-06, feasibility=1e-09, rounds=1, iterative refinement max=2. Actual area, overlap, fixed/preplaced, nonnegative checks remain unchanged. No training or public-data development.

## Files

- my_optimizer.py: single official entry.
- CONFIG.json: immutable tolerances, budgets, restarts and backend.
- CHECKPOINTS.json: shared v020 weights.
- runtime.py (v100): bind private initial projection settings; do not modify archived modules.
- DESIGN.md: method and roles.
- runs/: ignored local output.

- INTERNAL_EVIDENCE.json：本候选全部内部比较摘要、原SHA及证据路径。
