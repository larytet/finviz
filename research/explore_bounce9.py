import numpy as np
exec(open("explore_bounce1.py").read().split("res=[]")[0])
def cl_(g,tol=8,gap=8):
    hit=np.flatnonzero(np.abs(g)<=tol); cl=[]; last=-999
    for b in hit:
        if b-last>gap: cl.append([b])
        else: cl[-1].append(b)
        last=b
    return cl
def cnt_rel(g,f,tol=8,gap=8,mode="max"):
    cl=cl_(g,tol,gap)
    if not cl: return 0
    ref=max(g.max(),1) if mode=="max" else max(np.percentile(np.abs(g),90),1)
    n=1; prev=cl[0]
    for c in cl[1:]:
        exc=g[prev[-1]:c[0]+1].max()
        if exc>=f*ref: n+=1
        prev=c
    return n
for mode in ("max","p90"):
    for f in (0.0,0.05,0.1,0.15,0.2,0.25,0.3,0.4):
        for tol,gap in ((8,8),(8,3),(10,3),(8,0)):
            a=np.mean([cnt_rel(d["g"],f,tol,gap,mode)==d["b"] for d in D])
            if a>0.69: print(mode,f,tol,gap,round(a,3))
