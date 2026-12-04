"""Enable persistent Numba cache for immutable, allowlisted first-stage kernels."""
import importlib
from numba.core.registry import CPUDispatcher

MODULES=(
    'v020_refined_reference.scanline',
    'v048_exact_geometry.sweep',
    'v049_timed_contact_repair.repair',
    'v052_compiled_geometry.kernels',
    'v053_compiled_contacts.kernels',
    'v059_compiled_pipeline.continuous',
)
_enabled=False

def enable():
    global _enabled
    if _enabled:return
    prefix='project.ml.initial_placement.experiments.versions.'
    seen=set()
    for name in MODULES:
        module=importlib.import_module(prefix+name)
        for value in vars(module).values():
            if isinstance(value,CPUDispatcher) and value.py_func.__module__==module.__name__ and id(value) not in seen:
                value.enable_caching();seen.add(id(value))
    _enabled=True
