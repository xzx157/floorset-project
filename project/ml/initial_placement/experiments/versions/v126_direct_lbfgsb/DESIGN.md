# v126_direct_lbfgsb

v125 plus direct reverse-communication driver of the same SciPy L-BFGS-B Fortran routine, same objective, bounds, tolerances, iteration and line-search limits. Unsupported binary interfaces fall back to public scipy minimize.

Internal validation selects the algorithm before frozen public acceptance. No accuracy guarantee beyond measured full layout Cost. Official solve includes all inference and geometry work; initialization is separate.

## Files

- my_optimizer.py: official input/output entry.
- CONFIG.json: original v124 budgets and explicit acceleration flags.
- CHECKPOINTS.json: immutable v020 checkpoint reference.
- DESIGN.md: design, limitations and evidence.
- runs/: local generated evaluations, ignored by Git.
- driver.py: SciPy reverse-communication L-BFGS-B adapter.

The driver is adapted from SciPy1.11.4 `_lbfgsb_py`; retain SCIPY_LICENSE.txt. Settings follow [SciPy L-BFGS-B documentation](https://docs.scipy.org/doc/scipy/reference/optimize.minimize-lbfgsb.html).
