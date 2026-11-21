"""Analytic, compiled geometry objective for Transformer-guided placement."""

import numpy as np
import time
from numba import njit
from scipy.optimize import minimize


@njit(nogil=True, cache=False)
def energy(z, base, shape_index, edges, pin_edges, pins, flags, group_edges,
           wire_reference, area_reference, penalty):
    n = len(base)
    width, height = base[:, 2].copy(), base[:, 3].copy()
    for i in range(n):
        k = shape_index[i]
        if k >= 0:
            width[i] *= np.exp(z[2*n+k]*.5)
            height[i] *= np.exp(-z[2*n+k]*.5)
    g = np.zeros(len(z))
    gw, gh = np.zeros(n), np.zeros(n)
    W, H = z[-2]-z[-4], z[-1]-z[-3]
    value = 0.
    a = W*H/area_reference-1
    if a > 0:
        value += .5*a
        g[-2] += .5*H/area_reference
        g[-1] += .5*W/area_reference
        g[-4] -= .5*H/area_reference
        g[-3] -= .5*W/area_reference
    if W*H < 1.:
        delta = 1.-W*H
        value += 20*delta*delta
        g[-2] -= 40*delta*H
        g[-1] -= 40*delta*W
        g[-4] += 40*delta*H
        g[-3] += 40*delta*W
    wire = 0.
    wire_gx, wire_gy = np.zeros(n), np.zeros(n)
    for row in edges:
        i, j, weight = int(row[0]), int(row[1]), row[2]
        dx, dy = z[i]-z[j], z[n+i]-z[n+j]
        sx, sy = np.sqrt(dx*dx+1e-8), np.sqrt(dy*dy+1e-8)
        wire += weight*(sx+sy)
        wire_gx[i] += weight*dx/sx
        wire_gx[j] -= weight*dx/sx
        wire_gy[i] += weight*dy/sy
        wire_gy[j] -= weight*dy/sy
    for row in pin_edges:
        p, i, weight = int(row[0]), int(row[1]), row[2]
        dx, dy = z[i]-pins[p,0], z[n+i]-pins[p,1]
        sx, sy = np.sqrt(dx*dx+1e-8), np.sqrt(dy*dy+1e-8)
        wire += weight*(sx+sy)
        wire_gx[i] += weight*dx/sx
        wire_gy[i] += weight*dy/sy
    if wire > wire_reference:
        value += .5*(wire/wire_reference-1)
        g[:n] += .5*wire_gx/wire_reference
        g[n:2*n] += .5*wire_gy/wire_reference
    for i in range(n):
        for j in range(i+1,n):
            dx,dy = z[i]-z[j],z[n+i]-z[n+j]
            px = .5*(width[i]+width[j])-abs(dx)
            py = .5*(height[i]+height[j])-abs(dy)
            if px > 0 and py > 0:
                if px < py:
                    value += penalty*px*px
                    v = 2*penalty*px
                    sign = 1. if dx >= 0 else -1.
                    g[i] -= v*sign;g[j] += v*sign
                    gw[i] += .5*v;gw[j] += .5*v
                else:
                    value += penalty*py*py
                    v = 2*penalty*py
                    sign = 1. if dy >= 0 else -1.
                    g[n+i] -= v*sign;g[n+j] += v*sign
                    gh[i] += .5*v;gh[j] += .5*v
    for i in range(n):
        lo_x,lo_y = z[i]-.5*width[i]-z[-4],z[n+i]-.5*height[i]-z[-3]
        hi_x,hi_y = z[i]+.5*width[i]-z[-2],z[n+i]+.5*height[i]-z[-1]
        for axis in range(2):
            low = lo_x if axis == 0 else lo_y
            high = hi_x if axis == 0 else hi_y
            coordinate = i+axis*n
            if low < 0:
                value += penalty*low*low
                v = 2*penalty*low
                g[coordinate] += v
                g[-4+axis] -= v
                if axis == 0:gw[i] -= .5*v
                else:gh[i] -= .5*v
            if high > 0:
                value += penalty*high*high
                v = 2*penalty*high
                g[coordinate] += v;g[-2+axis] -= v
                if axis == 0:gw[i] += .5*v
                else:gh[i] += .5*v
        code = int(flags[i,4])
        for bit in range(4):
            if not (code & (1<<bit)):
                continue
            axis = 0 if bit < 2 else 1
            upper = bit == 1 or bit == 2
            distance = (hi_x if axis == 0 else hi_y) if upper else (lo_x if axis == 0 else lo_y)
            coefficient = min(penalty,500.)
            value += coefficient*distance*distance
            v = 2*coefficient*distance
            g[i+axis*n] += v
            g[(-2 if upper else -4)+axis] -= v
            if axis == 0:gw[i] += (.5 if upper else -.5)*v
            else:gh[i] += (.5 if upper else -.5)*v
    for row in group_edges:
        i,j = int(row[0]),int(row[1])
        dx,dy = z[i]-z[j],z[n+i]-z[n+j]
        gaps = np.array([abs(dx)-.5*(width[i]+width[j]),abs(dy)-.5*(height[i]+height[j])])
        coefficient = min(penalty,500.)
        for axis in range(2):
            gap = gaps[axis]
            if gap <= 0:continue
            value += coefficient*gap*gap
            v = 2*coefficient*gap
            sign = 1. if (dx if axis == 0 else dy) >= 0 else -1.
            g[i+axis*n] += v*sign;g[j+axis*n] -= v*sign
            if axis == 0:gw[i] -= .5*v;gw[j] -= .5*v
            else:gh[i] -= .5*v;gh[j] -= .5*v
    for i in range(n):
        k = shape_index[i]
        if k >= 0:g[2*n+k] += .5*(gw[i]*width[i]-gh[i]*height[i])
    for k in range(2*n,len(z)-4):
        value += .0005*z[k]*z[k]
        g[k] += .001*z[k]
    return value,g


def warmup():
    base = np.array([[0.,0.,1.,1.]])
    energy(np.array([.5,.5,0.,0.,0.,1.,1.]),base,np.array([0],dtype=np.int64),
           np.empty((0,3)),np.empty((0,3)),np.empty((0,2)),np.zeros((1,5)),
           np.empty((0,2)),1.,1.03,30.)


def optimize(rectangles, shape_index, flags, known, edges, pin_edges, pins, group_edges,
             wire_reference, area_reference, seed=0,deadline=float('inf')):
    n = len(rectangles)
    k = int(shape_index.max(initial=-1))+1
    centers = rectangles[:,:2]+rectangles[:,2:]/2
    extent = np.ptp(pins,axis=0) if len(pins)>1 else np.array([1.,1.])
    aspect = np.clip(extent[0]/max(extent[1],1e-6),.25,4.)
    frame = np.sqrt(area_reference*np.array([aspect,1/aspect]))
    fixed = flags[:,1] > 0
    low=np.zeros(2)
    for axis,bit in [(0,1),(1,8)]:
        members=np.flatnonzero(fixed & ((flags[:,4].astype(int)&bit)>0))
        if len(members):low[axis]=known[members[0],axis]
    if fixed.any():frame=np.maximum(frame,(known[fixed,:2]+known[fixed,2:]).max(0)-low)
    frame=np.maximum(frame,rectangles[:,2:].max(0))
    z = np.r_[centers.T.reshape(-1),np.zeros(k),low,low+frame]
    if seed:
        rng=np.random.default_rng(seed)
        z[:2*n] += rng.normal(0,.025,2*n)
        z[2*n:2*n+k] += rng.normal(0,.15,k)
    limit=max(4.,float((low+frame).max())*2,float(centers.max())*2)
    bounds=[(0.,limit)]*(2*n)+[(-4.,4.)]*k+[(0.,limit)]*2+[(.01,limit)]*2
    for axis,lower_bit,upper_bit in [(0,1,2),(1,8,4)]:
        for bit,offset in [(lower_bit,-4),(upper_bit,-2)]:
            members=np.flatnonzero(fixed & ((flags[:,4].astype(int)&bit)>0))
            if len(members):
                value=known[members[0],axis]+(known[members[0],axis+2] if offset==-2 else 0.)
                bounds[offset+axis]=(value,value)
    for i in np.flatnonzero(fixed):
        bounds[i]=(centers[i,0],centers[i,0]);bounds[n+i]=(centers[i,1],centers[i,1])
    for penalty,iterations in [(30.,80),(300.,120),(3000.,140)]:
        if time.perf_counter()>=deadline:break
        latest=[z]
        def callback(x):
            latest[0]=x.copy()
            if time.perf_counter()>=deadline:raise TimeoutError('Placement iteration budget')
        try:
            result=minimize(energy,z,args=(rectangles,shape_index,edges,pin_edges,pins,flags,group_edges,
                                          wire_reference,area_reference,penalty),method='L-BFGS-B',jac=True,
                            bounds=bounds,callback=callback,options=dict(maxiter=iterations,ftol=1e-11,gtol=1e-7,maxls=25,maxcor=15))
            z=result.x
        except TimeoutError:
            z=latest[0];break
    r=rectangles.copy()
    for i in range(n):
        if shape_index[i] >= 0:
            delta=z[2*n+shape_index[i]]*.5
            r[i,2]*=np.exp(delta);r[i,3]*=np.exp(-delta)
    r[:,:2]=z[:2*n].reshape(2,n).T-r[:,2:]/2
    r[fixed]=known[fixed]
    return r,z[-2:]-z[-4:-2]
