"""Private relaxation iteration budget; archived functions remain unchanged."""
import json
from project.ml.initial_placement.experiments.versions.v080_confidence300 import runtime as parent
from project.ml.initial_placement.experiments.versions.v052_compiled_geometry.runtime import fork
class BudgetOptimizer(parent.ConfidenceOptimizer):
    def __init__(self,folder,verbose=False):
        super().__init__(folder,verbose)
        config=json.loads((folder/'CONFIG.json').read_text())
        continuous=fork('v059_compiled_pipeline.continuous',ITERATIONS=tuple(config['continuous_iterations']))
        continuous.warmup()
        self.legalizer.solve.__wrapped__.__globals__['legalize'].__globals__['optimize']=continuous.optimize
