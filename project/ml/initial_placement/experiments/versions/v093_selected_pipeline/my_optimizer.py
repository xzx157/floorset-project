"""Official entry: unchanged Transformer weights and internally selected budgets."""
import json
from pathlib import Path
import time
from project.ml.initial_placement.experiments.versions.v059_compiled_pipeline import runtime as engine
from project.ml.initial_placement.experiments.versions.v089_release_pipeline import model,output

class MyOptimizer(engine.ConfiguredOptimizer):
    def __init__(self,verbose=False):
        started=time.perf_counter()
        folder=Path(__file__).resolve().parent
        config=json.loads((folder/'CONFIG.json').read_text())
        super().__init__(folder,verbose)
        self.legalizer.model=model.prepare(self.legalizer.model,self.legalizer.device)
        output.configure(self.legalizer,config)
        self._synchronize()
        self.initialization_seconds=time.perf_counter()-started
