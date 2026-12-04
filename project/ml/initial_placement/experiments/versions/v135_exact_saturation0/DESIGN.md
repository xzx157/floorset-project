# v135_exact_saturation0

Keep original legalization and full position QP. After the QP, omit only the exact shape cone when all soft constraints are satisfied and the frozen input-derived proxy gap is at most 0.0. Always retain sweep, contact repair, bounded ECBL and final hard legality validation. Proxy estimates can err; select only with fixed v057 layout ratio <=1.05 and lower overall timed Cost on internal data, followed by frozen public acceptance.

## Files

- my_optimizer.py: official input/output entry.
- CONFIG.json: fixed budgets and exact proxy gate.
- CHECKPOINTS.json: unchanged original weights.
- DESIGN.md: design and limits.
- runs/: generated local evidence, Git ignored.
- runtime.py: installs private geometry code.
- geometry.py: staged pipeline with post-QP proxy gate.
