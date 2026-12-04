# v118_projection_half_geometry

Retain original full continuous iterations and original1.15 three-start recovery. Use v103 one initial projection, tight1e-9 tolerances and isolated0.11.1 QDLDL. Geometry overrides: {'qp_setup': 0.002, 'qp_per_block': 0.00025, 'shape_per_block': 0.00035}. Existing physical acceptance, hard checks, sweep/contact/ECBL recovery remain. Gate internal/frozen public quality and time; do not infer quality from runtime.

Files: my_optimizer.py uses v100 private runtime; CONFIG.json freezes budgets, CHECKPOINTS.json references shared weights, DESIGN.md records changes; runs/ contains ignored local raw outputs.

- INTERNAL_EVIDENCE.json：本候选全部内部比较摘要、原SHA及证据路径。
