# v128_scoped_bfloat16

v126 plus scoped CUDA BF16 autocast for neural forward. Original stored weights and hard legality checks stay FP32/FP64. Floating-point differences may change downstream local optimization.

Internal validation selects the algorithm before frozen public acceptance. No accuracy guarantee beyond measured full layout Cost. Official solve includes all inference and geometry work; initialization is separate.

## Files

- my_optimizer.py: official input/output entry.
- CONFIG.json: original v124 budgets and explicit acceleration flags.
- CHECKPOINTS.json: immutable v020 checkpoint reference.
- DESIGN.md: design, limitations and evidence.
- runs/: local generated evaluations, ignored by Git.
