# v132_proxy_exit0

After original complete hard legalization, skip additional geometry only if all soft constraints are satisfied and the input/Transformer-derived frozen training proxy predicts quality gap at most 0.0. The official hidden reference is never accessed. The proxy is imperfect, so the fixed v057 5% measured quality gate is mandatory. Hard checking and nonnegative output remain mandatory. Other inputs retain full v126 geometry.

## Files

- my_optimizer.py: official input/output entry.
- CONFIG.json: explicit original budgets and early gap.
- CHECKPOINTS.json: unchanged original checkpoint.
- DESIGN.md: method and limitations.
- runs/: local generated evaluations, Git ignored.
- runtime.py: private geometry early exit, diagnostics and original fallback.
