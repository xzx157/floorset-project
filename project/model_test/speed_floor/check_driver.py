"""Verify private ABI parity against public SciPy on bounded SPD quadratics."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    out=a.output.resolve();assert out.is_relative_to(ROOT/'project') and not out.exists()
    import numpy as np
    import scipy
    from scipy.optimize import minimize
    from project.ml.initial_placement.experiments.versions.v126_direct_lbfgsb import driver
    assert driver.SUPPORTED
    rng=np.random.default_rng(123);rows=[]
    for n in (5,30,120):
        matrix=rng.normal(size=(n,n));matrix=matrix.T@matrix+.01*np.eye(n)
        linear=rng.normal(size=n);x=rng.uniform(-1,1,n);bounds=[(-2.,2.)]*n;bounds[0]=(.3,.3)
        def energy(z):return .5*z@matrix@z+linear@z,matrix@z+linear
        options=dict(maxiter=140,ftol=1e-11,gtol=1e-7,maxls=25,maxcor=15)
        control=minimize(energy,x,jac=True,method='L-BFGS-B',bounds=bounds,options=options)
        candidate=driver.minimize(energy,x,jac=True,method='L-BFGS-B',bounds=bounds,options=options)
        assert np.array_equal(control.x,candidate.x) and control.nit==candidate.nit and control.nfev==candidate.nfev
        rows.append(dict(variables=n,iterations=candidate.nit,evaluations=candidate.nfev,bitwise_equal=True))
    result=dict(scope='Synthetic ABI check only; not performance evidence',scipy=scipy.__version__,numpy=np.__version__,driver_sha256=hashlib.sha256(Path(driver.__file__).read_bytes()).hexdigest(),rows=rows)
    out.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))

if __name__=='__main__':main()
