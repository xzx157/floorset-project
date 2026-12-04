"""Load a second binary without replacing the control's clarabel module."""
import importlib.util,os,sys
from pathlib import Path
from types import SimpleNamespace

def load(backend,threads):
    name='_floorset_clarabel_011'
    if name not in sys.modules:
        path=Path(os.environ.get('FLOORSET_CLARABEL011_PATH',str(Path.home()/'芯片设计自动化/environments/clarabel-011/clarabel')))
        spec=importlib.util.spec_from_file_location(name,path/'__init__.py',submodule_search_locations=[str(path)])
        module=importlib.util.module_from_spec(spec);sys.modules[name]=module;spec.loader.exec_module(module)
    module=sys.modules[name]
    assert module.__version__=='0.11.1'
    class Facade:
        def __getattr__(self,name):return getattr(module,name)
        def DefaultSettings(self):
            settings=module.DefaultSettings();settings.direct_solve_method=backend;settings.max_threads=threads
            return settings
    return Facade()
