"""Compiled implementation of v005's deterministic scanline decisions."""

import numpy as np
from numba import njit


@njit(inline='always')
def candidate_cost(x,y,i,r,flags,placed,px,py):
    adjacent=0;w,h=r[i,2],r[i,3]
    if flags[i,3]>0:
        for j in range(len(r)):
            if not placed[j] or flags[j,3]!=flags[i,3]:continue
            a,b,c,d=r[j]
            horizontal=(abs(x+w-a)<1e-7 or abs(x-a-c)<1e-7) and min(y+h,b+d)-max(y,b)>1e-7
            vertical=(abs(y+h-b)<1e-7 or abs(y-b-d)<1e-7) and min(x+w,a+c)-max(x,a)>1e-7
            if horizontal or vertical:adjacent+=1
    return np.hypot(x-px,y-py)-.2*adjacent


@njit(nogil=True,cache=False)
def greedy(rectangles,flags):
    r=rectangles.copy();n=len(r);placed=flags[:,1]>0
    for step in range(n-int(placed.sum())):
        chosen=-1;best_count=-1;best_boundary=False;best_area=-1.
        for i in range(n):
            if placed[i]:continue
            count=0
            if flags[i,3]>0:
                for j in range(n):
                    if placed[j] and flags[j,3]==flags[i,3]:count+=1
            boundary=flags[i,4]>0;area=r[i,2]*r[i,3]
            if count>best_count or (count==best_count and (boundary>best_boundary or (boundary==best_boundary and area>best_area))):
                chosen=i;best_count=count;best_boundary=boundary;best_area=area
        i=chosen;px=max(r[i,0],0.);py=max(r[i,1],0.);w,h=r[i,2],r[i,3]
        rows=np.empty(4*n+2);rows[0]=py;rows[1]=0.;count=2
        for j in range(n):
            if placed[j]:
                y,hh=r[j,1],r[j,3]
                rows[count]=y;rows[count+1]=y+hh;rows[count+2]=y-h;rows[count+3]=y+hh-h;count+=4
        rows=np.unique(rows[:count]);used=np.zeros(len(rows),dtype=np.bool_)
        best=np.inf;bx=0.;by=0.
        for trial in range(min(40,len(rows))):
            row=-1;distance=np.inf;selected_y=np.inf
            for j in range(len(rows)):
                if used[j] or rows[j]<0:continue
                d=abs(rows[j]-py)
                if d<distance or (d==distance and rows[j]<selected_y):row=j;distance=d;selected_y=rows[j]
            if row<0:break
            used[row]=True;y=rows[row]
            left=np.empty(n);right=np.empty(n);m=0
            for j in range(n):
                if placed[j] and y<r[j,1]+r[j,3]-1e-10 and r[j,1]<y+h-1e-10:
                    a,b=r[j,0],r[j,0]+r[j,2];k=m
                    while k>0 and (a<left[k-1] or (a==left[k-1] and b<right[k-1])):
                        left[k]=left[k-1];right[k]=right[k-1];k-=1
                    left[k]=a;right[k]=b;m+=1
            cursor=0.
            for j in range(m+1):
                available=j==m or left[j]-cursor>=w
                if available:
                    x=max(cursor,px) if j==m else max(cursor,min(px,left[j]-w))
                    cost=candidate_cost(x,y,i,r,flags,placed,px,py)
                    if cost<best or (cost==best and (x<bx or (x==bx and y<by))):best=cost;bx=x;by=y
                if j<m:cursor=max(cursor,right[j])
            # Empty blocking list has the same final candidate x=px.
        r[i,0]=bx;r[i,1]=by;placed[i]=True
    return r


def warmup():
    greedy(np.array([[0.,0.,1.,1.],[.5,.5,1.,1.],[2.,0.,1.,1.]]),np.zeros((3,5)))
