"""Apply complete geometry budgets to owned function globals."""
import json
from project.ml.initial_placement.experiments.versions.v083_short_continuous import runtime as parent
class GeometryOptimizer(parent.BudgetOptimizer):
    def __init__(self,folder,verbose=False):
        super().__init__(folder,verbose)
        config=json.loads((folder/'CONFIG.json').read_text())
        scope=self._configured_solve.__func__.__globals__['refine_geometry'].__globals__
        scope.update(QP_SETUP_SECONDS=config['qp_setup'],QP_SECONDS_PER_BLOCK=config['qp_per_block'],EXTRA_SHAPE_SECONDS_PER_BLOCK=config['shape_per_block'],SHAPE_COST_GAP=config['shape_gap'])
        scope['refine_exact'].__globals__.update(EXACT_SECONDS_PER_BLOCK=config['exact_per_block'],MAX_EXACT_PASSES=config['exact_passes'])
