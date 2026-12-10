import numpy as np, pickle, collections
from rules import same
D=pickle.load(open("/tmp/selpiv_full.pkl","rb"))
W=np.array([-1.982,-0.631,0.806,1.42,0.424,0.672,1.489,-4.32,3.166,0.405])
rows=[]
for d in D:
    if d is None: continue
    F,coords,f=d; ls=F[:,10]; sc=F[:,:10]@W
    order=np.argsort(-sc); b=order[0]
    # second: best-scoring candidate not the same line as the first and not sharing its anchor
    sec=[k for k in order[1:] if not same(coords[k][0],coords[k][1],{"x1":coords[b][0],"y2":coords[b][1]}) and coords[k][2]!=coords[b][2]]
    s2=sec[0] if sec else None
    fv=sorted(f,key=lambda q:-q["strength"])
    two=len(f)>=2
    second_match = two and s2 is not None and same(coords[s2][0],coords[s2][1],fv[1])
    rows.append(dict(two=two,ls1=ls[b],ls2=ls[s2] if s2 is not None else -9,gap=sc[b]-(sc[s2] if s2 is not None else -99),second_match=second_match,first_ok=same(coords[b][0],coords[b][1],fv[0]),n=len(sec)))
two=np.array([r["two"] for r in rows]); print("windows",len(rows),"P(two)",two.mean().round(3))
for key in ("ls2","gap","ls1"):
    v=np.array([r[key] for r in rows]); best=(0,None,None)
    for t in np.quantile(v,np.linspace(0.02,0.98,49)):
        for sgn in (1,-1):
            acc=np.mean((sgn*(v-t)>0)==two); best=max(best,(acc,t,sgn))
    print(f"{key}: best threshold acc {best[0]:.3f} (t={best[1]:.2f}, sign {best[2]})  vs never {1-two.mean():.3f}")
print("when Finviz has two lines: our second candidate matches Finviz's second line %.3f"%np.mean([r["second_match"] for r in rows if r["two"]]))
