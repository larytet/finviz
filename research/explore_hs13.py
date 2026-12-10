import numpy as np, collections
exec(open("explore_hs12.py").read().split("best=[]")[0])
rows=[]
for d in W:
    tr=triple(d,10,9,"latest","earliest",90,160)
    if not tr: continue
    ls,H,rs=tr; v=d["v"]
    n1=v[ls:H+1].min(); n2=v[H:rs+1].min(); head=v[H]
    f=dict(y=d["t"] is not None, H=H, ls=ls, rs=rs, lsh=(v[ls]-n1)/(head-n1+1e-9), rsh=(v[rs]-n2)/(head-n2+1e-9),
           dl=head-v[ls], dr=head-v[rs], sym=abs(v[ls]-v[rs]), neck=abs(n1-n2), tl=H-ls, trr=rs-H, tsym=abs((H-ls)-(rs-H)),
           end=v[rs]-v[199], ordL=d["o"][ls][1], ordR=d["o"][rs][0], pre=v[ls]-v[:ls+1].min() if ls>0 else 0,
           depth_after=v[rs]-v[rs:].min(), lsr=(v[ls]-n1), rsr=(v[rs]-n2), Hh=head-max(n1,n2), kind=d["kind"])
    rows.append(f)
P=[r for r in rows if r["y"]]; N=[r for r in rows if not r["y"]]; print("cands",len(rows),"pos",len(P))
keys=[k for k in rows[0] if k!="y"]
for k in keys:
    a=np.array([r[k] for r in P],float); b=np.array([r[k] for r in N],float)
    # best single threshold (either direction) precision at full-ish recall
    print(f"{k:12s} pos {np.round(np.percentile(a,[0,50,100]),1)}  neg {np.round(np.percentile(b,[5,50,95]),1)}")
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import cross_val_predict
Xm=np.array([[r[k] for k in keys] for r in rows]); y=np.array([r["y"] for r in rows])
pr=cross_val_predict(GradientBoostingClassifier(n_estimators=150,max_depth=2,learning_rate=0.05),Xm,y,cv=5,method="predict_proba")[:,1]
o=np.argsort(-pr); print("GBM CV: top %d contain %d positives; top 40 contain %d"%(len(P),y[o[:len(P)]].sum(),y[o[:40]].sum()))
