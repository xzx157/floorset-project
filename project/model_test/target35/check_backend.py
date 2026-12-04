"""Check isolated solver types/keyword defaults and pin installed backend files."""
import argparse,hashlib,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
sys.path[:0]=[str(ROOT),str(ROOT/'iccad2026contest')]

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    assert not a.output.exists() and a.output.resolve().is_relative_to(ROOT/'project')
    import clarabel,numpy as np
    from scipy import sparse
    from project.ml.initial_placement.experiments.versions.v097_clarabel011_qdldl.backend import load
    from project.ml.initial_placement.experiments.versions.v097_clarabel011_qdldl.runtime import clone_class
    from project.ml.initial_placement.experiments.versions.v048_exact_geometry.geometry import ConicRows
    assert clarabel.__version__=='0.9.0'
    backend=load('qdldl',2);module=sys.modules['_floorset_clarabel_011']
    rows=clone_class(ConicRows,backend)();rows.add({0:1.},0.);rows.add({1:1.},0.,equality=True)
    matrix,rhs,cones=rows.matrix(2)
    assert isinstance(cones[0],backend.ZeroConeT) and isinstance(cones[1],backend.NonnegativeConeT)
    linear=[]
    for method in ['qdldl','faer']:
        options=module.DefaultSettings();options.verbose=False;options.direct_solve_method=method;options.max_threads=2
        solver=module.DefaultSolver(sparse.eye(2,format='csc'),np.array([-1.,-1.]),-sparse.eye(2,format='csc'),np.zeros(2),[module.NonnegativeConeT(2)],options)
        solution=solver.solve();assert str(solution.status)=='Solved' and np.allclose(solution.x,[1.,1.],atol=1e-7)
        linear.append(dict(requested=method,actual=str(solver.get_info().linsolver)))
    files={}
    for package in [clarabel,module]:
        for f in Path(package.__file__).parent.iterdir():
            if f.is_file():files[str(f)]=hashlib.sha256(f.read_bytes()).hexdigest()
    result=dict(control_version=clarabel.__version__,candidate_version=module.__version__,linear_solvers=linear,files=files,private_class_fixture='Keyword-only defaults and isolated equality/inequality cone types passed',scope='Synthetic only; no layout or evaluation data read')
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
if __name__=='__main__':main()
