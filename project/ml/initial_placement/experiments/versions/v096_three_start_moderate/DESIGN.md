# v096_three_start_moderate

Only the three continuous iteration limits change to [60, 90, 110]. Preserve original primary0 and secondary17/41, original1.15 trigger, unchanged v073 geometry and legality checks, original checkpoint. Unlike v093, quality recovery starts are preserved. Internal-only candidate until frozen official acceptance.

## Files

- my_optimizer.py: official entry using the private v086 runtime.
- CONFIG.json: iteration and geometry/restart budgets.
- CHECKPOINTS.json: shared unchanged v020 weights.
- DESIGN.md: method and file roles.
- runs/: generated local raw records, ignored by Git.

- INTERNAL_EVIDENCE.json：本候选全部内部比较摘要、原SHA及证据路径。
