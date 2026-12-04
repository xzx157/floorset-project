# v105 faer sequential

Same algorithm and tolerances as v098, but a single faer thread avoids per-solve parallel scheduling overhead on small KKT systems. Original recovery starts and iteration limits retained.

Files: my_optimizer.py is the official entry via v097 runtime; CONFIG.json freezes backend/thread/budgets; CHECKPOINTS.json references shared weights; DESIGN.md records intent; runs/ holds ignored outputs.

- INTERNAL_EVIDENCE.json：本候选全部内部比较摘要、原SHA及证据路径。
