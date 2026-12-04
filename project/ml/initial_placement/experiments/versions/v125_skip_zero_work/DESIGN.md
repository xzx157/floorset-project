# v125_skip_zero_work

Skip all shape-neighborhood preparation when its budget is zero. No neighborhood solver or candidate ran in v124 at budget zero.

Internal validation selects the algorithm before frozen public acceptance. No accuracy guarantee beyond measured full layout Cost. Official solve includes all inference and geometry work; initialization is separate.

## Files

- my_optimizer.py: official input/output entry.
- CONFIG.json: original v124 budgets and explicit acceleration flags.
- CHECKPOINTS.json: immutable v020 checkpoint reference.
- DESIGN.md: design, limitations and evidence.
- runs/: local generated evaluations, ignored by Git.
- runtime.py: private execution graph and scoped precision wrapper.
- geometry.py: same geometry stages with zero-budget work skipped.
