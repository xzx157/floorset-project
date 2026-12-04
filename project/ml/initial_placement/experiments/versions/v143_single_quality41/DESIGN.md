# v143_single_quality41

Keep v126 full iterations and full geometry. If primary seed0 is hard feasible but below the original proxy-quality trigger, evaluate only seed41 for additional quality. If primary has no hard-feasible candidate, always preserve both17/41 recovery seeds. Candidate ranking, final hard validation and fallback are unchanged. The reduced candidate set may worsen quality; fixed v057 +5% and lower combined timed Cost gates are mandatory.

## Files

- my_optimizer.py: official solve entry.
- CONFIG.json: explicit quality-only seed policy.
- CHECKPOINTS.json: unchanged original weights.
- DESIGN.md: method and limitation.
- runs/: local generated evidence, Git ignored.
