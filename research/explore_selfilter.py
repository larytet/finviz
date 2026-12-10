exec(open("explore_selpiv.py").read().split("base=np.array")[0])
import itertools
res={}
for cbmax,camax,jrec,pmin in itertools.product((0,1,2,3,5,99),(0,1,2,3,5,99),(60,30,20,10),(2,3)):
    ok=0
    for d in D:
        if d is None or not len(d[0]): continue
        F=d[0]; cb=np.expm1(F[:,0]); ca=np.expm1(F[:,1]); jback=F[:,7]*60; npv=F[:,9]
        m=(cb<=cbmax)&(ca<=camax)&(jback<jrec)&(npv>=pmin)
        if not m.any(): continue
        idx=np.flatnonzero(m); k=idx[np.argmax(F[idx,10])]; ok+=d[1][k]
    res[(cbmax,camax,jrec,pmin)]=ok/len(D)
for k,v in sorted(res.items(),key=lambda kv:-kv[1])[:10]: print(k,"%.4f"%v)
