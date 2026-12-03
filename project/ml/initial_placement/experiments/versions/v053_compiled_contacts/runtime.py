"""Private copies of frozen function globals; archived modules stay unchanged.

Only the named graph/check kernels differ. Original functions keep their exact
code objects, defaults and operation order. Each solve chain owns its globals,
so testing v050 in the same process still uses the original Python kernels.
"""
import importlib
from types import FunctionType, SimpleNamespace
from . import kernels

PREFIX = 'project.ml.initial_placement.experiments.versions.'


def fork(name, **overrides):
    module = importlib.import_module(PREFIX + name)
    scope = dict(vars(module))
    for key, value in vars(module).items():
        if isinstance(value, FunctionType) and value.__module__ == module.__name__:
            clone = FunctionType(value.__code__, scope, value.__name__, value.__defaults__, value.__closure__)
            clone.__kwdefaults__ = value.__kwdefaults__
            scope[key] = clone
    scope.update(overrides)
    return SimpleNamespace(**scope)


def build():
    from ..v020_refined_reference.kernels import LayoutQuality as OriginalQuality
    scope = dict(OriginalQuality.evaluate.__globals__, group_components=kernels.group_components)
    evaluate = FunctionType(OriginalQuality.evaluate.__code__, scope)
    class Quality(OriginalQuality):
        pass
    Quality.evaluate = evaluate
    common = dict(contact_tree=kernels.contact_tree, group_tree=kernels.group_tree, reduce_pairs=kernels.reduce_pairs, valid_layout=kernels.valid_layout,
                  group_components=kernels.group_components, LayoutQuality=Quality)
    conic = fork('v020_refined_reference.conic', **common)
    legalize = fork('v020_refined_reference.legalize', **common, repair=conic.repair)
    polish = fork('v020_refined_reference.polish', **common)
    neighborhood = fork('v020_refined_reference.neighborhood', **common, primitives=polish.primitives)
    position = fork('v053_compiled_contacts.position', **common, primitives=polish.primitives)
    exact = fork('v048_exact_geometry.geometry', **common, primitives=polish.primitives)
    geometry = fork('v049_timed_contact_repair.geometry', **common, polish=position.polish,
                    refine_exact=exact.refine_exact, refine_shapes=neighborhood.refine,
                    primitives=polish.primitives)
    return legalize.legalize, geometry.refine
