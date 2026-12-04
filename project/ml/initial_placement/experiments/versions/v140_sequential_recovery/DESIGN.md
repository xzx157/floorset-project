# v140_sequential_recovery

v126 with identical seed set, trigger and candidate ranking. Evaluate secondary seeds17/41 sequentially to test GIL/BLAS contention against original two-worker execution. Changes elapsed-time budgets downstream and therefore may change accepted geometry. No reduction in candidate count. Select only on complete solves.

## Files

- my_optimizer.py: installs instance-owned legalizer and official entry.
- legalize.py: original recovery policy with sequential scheduling.
- CONFIG.json: fixed v126 budgets.
- CHECKPOINTS.json: unchanged original weights.
- DESIGN.md: scheduling hypothesis and limits.
- runs/: generated evidence, Git ignored.
