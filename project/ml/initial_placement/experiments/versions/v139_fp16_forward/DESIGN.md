# v139_fp16_forward

Use v126 geometry and direct L-BFGS-B. Convert the instance-owned scripted neural model and floating features/relations to FP16, without autocast, keeping masks/indices intact and original outputs cast to FP32. Original stored checkpoint is unchanged; no training. All CPU geometry and legality checks stay FP64. Numerical changes can alter optimization paths, so full quality and overall timed Cost gates apply. Constructor warms synthetic inputs only.

## Files

- my_optimizer.py: official entry, dtype adapter and synthetic neural warmup.
- CONFIG.json: original v126 budgets.
- CHECKPOINTS.json: unchanged FP32 stored weights.
- DESIGN.md: method and numerical limitations.
- runs/: generated evidence, Git ignored.
