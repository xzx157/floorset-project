# v122_projection_micro_geometry

Same tight1e-9 single initial projection, full continuous iterations and original three-start recovery as v103. Refines v120 geometry budget: {'qp_setup': 0.001, 'qp_per_block': 0.0001, 'shape_per_block': 0.0002}. Retains exact joint HPWL/shape conic pass, hard checks, sweep, residual repair and ECBL. No training, labels or public IDs used by inference.

Files: my_optimizer.py is official entry via v100 runtime; CONFIG.json immutable budgets/backend; CHECKPOINTS.json shared v020 weights; DESIGN.md method; runs/ generated ignored artifacts.

- INTERNAL_EVIDENCE.json：本候选全部内部比较摘要、原SHA及证据路径。
