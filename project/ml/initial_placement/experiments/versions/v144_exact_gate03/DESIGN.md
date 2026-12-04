# v144_exact_gate03

Keep full original legalization, position QP, sweep, contact repair and ECBL. Skip exact shape pass if input-derived proxy gap <= 0.03, regardless of current soft count. Existing exact pass mainly preserves existing boundary/contact relations, and later dedicated soft repair remains active. Proxy is not official ground truth; require fixed v057 +5% layout gate and lower full timed Cost before adoption. No public tuning.

## Files

- my_optimizer.py: official entry.
- CONFIG.json: explicit budgets and exact policy.
- CHECKPOINTS.json: unchanged weights.
- DESIGN.md: design and limits.
- runs/: generated evidence, Git ignored.
- runtime.py: private exact scheduling graph.
- geometry.py: staged pipeline with explicit input-derived gate.
