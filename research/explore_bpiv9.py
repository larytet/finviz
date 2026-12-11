import numpy as np, itertools, os, sys, collections
sys.path.insert(0, os.path.expanduser("~/fvr/fvtop"))
import finviz_patterns as fp
exec(open("explore_bpiv7.py").read().split("res={}")[0])
pred=[len(fp._bounce_bars(g,i,j)) for bt,i,j,g in L]; true=[bt for bt,i,j,g in L]
print("n",len(L),"baseline %.3f"%np.mean(np.array(pred)==np.array(true)))
C=collections.Counter(zip(true,pred)); 
for t in range(1,8): print(t,[C.get((t,p),0) for p in range(0,9)])
# prominence-based local minima of g
def prom_count(g,i,j,P,Ta,Tb,M):
    # candidates: local minima (non-strict, order>=1) within band; prominence = min over sides of (max g between k and nearest lower-or-equal min) - g[k]
    n=len(g); cand=[]
    for k in range(i,n):
        if not (-Tb<=g[k]<=Ta): continue
        if k not in (i,j) and ((k>0 and g[k-1]<g[k]) or (k<n-1 and g[k+1]<g[k])): continue
        # left prominence
        lm=-1e9; a=k-1; okl=True
        while a>=i:
            lm=max(lm,g[a])
            if g[a]<g[k]: break
            a-=1
        left=lm-g[k] if a>=i else 1e9
        rm=-1e9; b=k+1
        while b<n:
            rm=max(rm,g[b])
            if g[b]<g[k]: break
            b+=1
        right=rm-g[k] if b<n else 1e9
        if k==i: left=1e9
        if k==j: right=max(right,P)
        if min(left,right)>=P: cand.append(k)
    c=0; last=-999
    for k in cand:
        if k-last>M: c+=1
        last=k
    return c
res={}
for P,Ta,Tb,M in itertools.product((5,8,10,15,20),(5,7,9),(8,10,12),(0,5,10)):
    res[(P,Ta,Tb,M)]=np.mean([prom_count(g,i,j,P,Ta,Tb,M)==bt for bt,i,j,g in L])
for k,v in sorted(res.items(),key=lambda kv:-kv[1])[:8]: print("prom",k,"%.3f"%v)
