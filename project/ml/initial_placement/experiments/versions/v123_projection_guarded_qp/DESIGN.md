# v123_projection_guarded_qp

Preserve the v118 tight1e-9 initial projection, full continuous iterations and original three-start recovery. Position-QP-focused budget variant {'qp_setup': 0.003, 'qp_per_block': 0.00035}. Developed after internal120 revealed QP-sensitive difficult cases; no public case was used. All final hard checks and original shared weights retained.

Files: my_optimizer.py uses private v100 runtime; CONFIG.json freezes budgets/backend, CHECKPOINTS.json shared weights, DESIGN.md method and limits; runs/ contains ignored raw records.

- INTERNAL_EVIDENCE.json：本候选全部内部比较摘要、原SHA及证据路径。
