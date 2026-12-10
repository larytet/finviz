import collections, numpy as np
exec(open("explore_bounce1.py").read().split("res=[]")[0])
T=np.arange(2,30.01,0.25)
rows=[]
for d in D:
    ok=[t for t in T if count(d["g"],t,8)==d["b"]]
    if not ok: continue
    lo,hi=min(ok),max(ok)
    g=d["g"]; L=len(g)
    bodyh=None
    rows.append((lo,hi,d["atr"],L,d["pxpct"][0],d["b"]))
R=np.array(rows); print("lines with a feasible px tol:",len(R),"/",len(D))
for name,k in (("atr px",2),("len bars",3),("px per 1% price",4)):
    f=R[:,k]
    for q in np.percentile(f,[0,25,50,75,100]): pass
    # best constant multiple c*f inside [lo,hi]
    best=max(((np.mean((R[:,0]<=c*f)&(c*f<=R[:,1])),c) for c in np.exp(np.linspace(np.log(0.01),np.log(10),400))))
    print(f"  tol = c*{name}: best c={best[1]:.4f}, feasible {best[0]:.3f}")
print("  constant tol best:", max((np.mean((R[:,0]<=c)&(c<=R[:,1])),c) for c in T))
# correlation of feasible-interval midpoint with features
mid=np.sqrt(R[:,0]*np.minimum(R[:,1],30))
for name,k in (("atr",2),("len",3),("pxpct",4),("b",5)): print(name, np.corrcoef(np.log(mid),np.log(R[:,k]))[0,1].round(3))
