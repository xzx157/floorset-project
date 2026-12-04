# v151_lbfgs_memory10

Use v142 full iterations and geometry, changing only L-BFGS-B history vectors maxcor from15 to10. Smaller history reduces dense quasi-Newton work but changes optimization trajectories and convergence; it is not an exact numerical transformation. No reference layouts are available to inference. Require fixed v057 +5% and improved overall Cost on internal validation before public freeze.

## Files

- my_optimizer.py: official solve entry.
- CONFIG.json: full original budgets and history size.
- CHECKPOINTS.json: unchanged original weights.
- DESIGN.md: method and limits.
- runs/: generated evidence, Git ignored.
- runtime.py: instance-owned SciPy option adapter.
