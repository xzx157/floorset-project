"""Official top-level compatible entry for the frozen version configuration."""
from pathlib import Path
from project.ml.initial_placement.experiments.versions.v059_compiled_pipeline.runtime import ConfiguredOptimizer

class MyOptimizer(ConfiguredOptimizer):
    def __init__(self,verbose=False):
        super().__init__(Path(__file__).resolve().parent,verbose)
