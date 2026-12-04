# v154_cached_kernels

Identical v142 numeric algorithm. Enable Numba persistent function caching for immutable first-stage compiled kernels before construction. Initial cache creation costs compilation time; subsequent fresh processes can load native kernels instead of recompiling. No original source or weights are changed. Cache location follows NUMBA_CACHE_DIR; it is server infrastructure, not a published binary. Cache misses or unsupported host CPUs recompile. Record both initial cache creation and later process construction separately; do not call hot-cache initialization a clean-install time. Full solve still includes every real-input computation and output.

## Files

- my_optimizer.py: official entry enabling the cache before normal construction.
- cache.py: explicit first-stage module allowlist and Numba dispatcher cache enablement.
- CONFIG.json: same v142 algorithm budgets.
- CHECKPOINTS.json: unchanged original checkpoint.
- DESIGN.md: cache behavior, cold/hot distinction and constraints.
- runs/: local generated evidence, Git ignored.
