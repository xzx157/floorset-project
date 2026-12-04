# v131_feasibility_restarts

v126 execution acceleration with independently measured restart scheduling: {"disable_quality_restarts": true}. Original full continuous iteration counts, QP and exact refinement budgets remain. Additional seeds always remain available when the first seed has no hard-feasible output. Input-only proxy scheduling may reduce quality, so the fixed v057 +5% gate and overall timed Cost gate are required. Never train or tune on public cases.

## Files

- my_optimizer.py: official solve entry using v125 private runtime.
- CONFIG.json: explicit budgets and restart policy.
- CHECKPOINTS.json: unchanged v020 weights.
- DESIGN.md: design and limitations.
- runs/: local generated evaluations, Git ignored.
