# v127_scoped_tf32

v126 plus TF32 CUDA matrix multiplications scoped to neural forward only. Restore prior global flags even on failure. No checkpoint changes. Floating-point differences may change downstream local optimization.

Internal validation selects the algorithm before frozen public acceptance. No accuracy guarantee beyond measured full layout Cost. Official solve includes all inference and geometry work; initialization is separate.

## Files

- my_optimizer.py: official input/output entry.
- CONFIG.json: original v124 budgets and explicit acceleration flags.
- CHECKPOINTS.json: immutable v020 checkpoint reference.
- DESIGN.md: design, limitations and evidence.
- runs/: local generated evaluations, ignored by Git.
