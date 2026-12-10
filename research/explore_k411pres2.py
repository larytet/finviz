import numpy as np, collections
from hz_common import windows
from rules import classify
rows=[]
for w in windows():
    R=[p for p in w["patterns"] if p["kind"]==2]; S=[p for p in w["patterns"] if p["kind"]==3]
    pats={(q["x1"],q["y1"],q["x2"],q["y2"],q["x3"],q["y3"],q["x4"],q["y4"]):q for q in w["patterns"] if 4<=q["kind"]<=11}
    for r in R:
        for s in S:
            k,w0,w1=classify((r["x1"],r["y1"],r["x2"],r["y2"]),(s["x1"],s["y1"],s["x2"],s["y2"]))
            if not k: continue
            rep=(r["x1"],r["y1"],r["x2"],r["y2"],s["x1"],s["y1"],s["x2"],s["y2"]) in pats
            later=max(r["x1"],s["x1"]); earlier=min(r["x1"],s["x1"])
            rows.append(dict(rep=rep,k=k,w0=w0,w1=w1,ratio=w1/w0,overlap=600-later,gapstart=later-earlier,nR=len(R),nS=len(S),
                minst=min(r["status"],s["status"]),Smin=min(r["strength"],s["strength"]),Smax=max(r["strength"],s["strength"]),
                rlen=600-r["x1"],slen=600-s["x1"],overlap_frac=(600-later)/(600-earlier)))
P=[r for r in rows if r["rep"]]; N=[r for r in rows if not r["rep"]]
print("reported",len(P),"not",len(N))
for k in ("k","w0","w1","ratio","overlap","gapstart","overlap_frac","nR","nS","minst","Smin","Smax","rlen","slen"):
    a=np.array([r[k] for r in P],float); b=np.array([r[k] for r in N],float)
    print(f"  {k:12s} reported p0/p10/p50/p90/p100 {np.round(np.percentile(a,[0,10,50,90,100]),2)}  not {np.round(np.percentile(b,[0,10,50,90,100]),2)}")
print("by kind:",{k:(sum(r['k']==k for r in P),sum(r['k']==k for r in N)) for k in range(4,12)})
