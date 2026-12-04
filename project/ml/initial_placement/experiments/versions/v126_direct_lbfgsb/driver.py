"""Same L-BFGS-B Fortran kernel, bypassing ScalarFunction and unused Hessian.

Matches scipy.optimize._lbfgsb_py reverse communication on the audited SciPy
binary. Private ABI is explicitly guarded; other SciPy releases use minimize.
All bound handling and optimizer stopping settings remain unchanged.
"""
from types import SimpleNamespace
import numpy as np
from scipy.optimize import _lbfgsb, minimize as original

SUPPORTED = hasattr(_lbfgsb,'types') and 'csave' in (_lbfgsb.setulb.__doc__ or '')

def minimize(fun,x0,args=(),method=None,jac=None,bounds=None,options=None):
    if not SUPPORTED or method!='L-BFGS-B' or jac is not True:
        return original(fun,x0,args=args,method=method,jac=jac,bounds=bounds,options=options)
    opts=options or {};n=len(x0);m=int(opts.get('maxcor',10));ftol=opts.get('ftol',2.220446049250313e-9)
    maxiter=opts.get('maxiter',15000);maxfun=opts.get('maxfun',15000);maxls=opts.get('maxls',20)
    low=np.array([(-np.inf if lo is None else lo) for lo,hi in bounds],dtype=np.float64)
    high=np.array([(np.inf if hi is None else hi) for lo,hi in bounds],dtype=np.float64)
    assert np.all(low<=high)
    x=np.clip(np.array(x0,dtype=np.float64,copy=True),low,high)
    dtype=_lbfgsb.types.intvar.dtype
    nbd=np.where(np.isfinite(low),np.where(np.isfinite(high),2,1),np.where(np.isfinite(high),3,0)).astype(dtype)
    low=np.where(np.isfinite(low),low,0.);high=np.where(np.isfinite(high),high,0.)
    f=np.array(0.,dtype=np.float64);g=np.zeros(n,dtype=np.float64)
    wa=np.zeros(2*m*n+5*n+11*m*m+8*m);iwa=np.zeros(3*n,dtype=dtype)
    task=np.zeros(1,dtype='S60');csave=np.zeros(1,dtype='S60')
    lsave=np.zeros(4,dtype=dtype);isave=np.zeros(44,dtype=dtype);dsave=np.zeros(29)
    task[:]='START';iterations=0;evaluations=0
    while True:
        _lbfgsb.setulb(m,x,low,high,nbd,f,g,ftol/np.finfo(float).eps,opts.get('gtol',1e-5),wa,iwa,task,-1,csave,lsave,isave,dsave,maxls)
        status=task.tobytes()
        if status.startswith(b'FG'):
            f,g=fun(x,*args);evaluations+=1
        elif status.startswith(b'NEW_X'):
            iterations+=1
            if iterations>=maxiter:task[:]='STOP: TOTAL NO. of ITERATIONS REACHED LIMIT'
            elif evaluations>maxfun:task[:]='STOP: TOTAL NO. of f AND g EVALUATIONS EXCEEDS LIMIT'
        else:break
    return SimpleNamespace(x=x,fun=f,jac=g,nit=iterations,nfev=evaluations,message=status.decode().strip('\x00').strip())
