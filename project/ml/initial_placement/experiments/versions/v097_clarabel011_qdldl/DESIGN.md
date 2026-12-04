# v097_clarabel011_qdldl

Uses an isolated Clarabel0.11.1 qdldl backend with two threads. Old Clarabel0.9 remains installed and used by controls. Iterations [80, 120, 140]; original three-start recovery and v073 geometric budgets retained. All matrices, original acceptance and actual hard geometry checks remain. No training. Backend defaults and numerical trajectories can differ, so quality is empirically gated.

Reference: https://clarabel.org/stable/user_guide_linsolvers/ . Install clarabel==0.11.1 --no-deps into a separate target; set FLOORSET_CLARABEL011_PATH to its clarabel package.

## Files

- my_optimizer.py: single official entry.
- CONFIG.json: immutable backend, threads, iterations and budgets.
- CHECKPOINTS.json: shared original v020 weights.
- DESIGN.md: design and dependencies.
- runtime.py and backend.py (v097 only): private function/class scopes and dual-version library loading.
- runs/: ignored local artifacts.

- INTERNAL_EVIDENCE.json：本候选全部内部比较摘要、原SHA及证据路径。
