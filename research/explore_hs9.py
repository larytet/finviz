import numpy as np
from hz_common import windows, X, pxw
from rules import original_lines, gaps_for, line_from, order
rows=[]
for w in windows():
    O=original_lines(w); Po,Pc=pxw(w["open"],w),pxw(w["close"],w)
    hs={(q["x2"],q["kind"]) for q in w["patterns"] if q["kind"] in (16,17)}
    for p in w["patterns"]:
        if p["kind"] not in (2,3): continue
        sg=1 if p["kind"]==2 else -1; top=p["kind"]==2
        body=np.minimum(Po,Pc) if top else np.maximum(Po,Pc); v=-sg*body
        inner=np.maximum(Po,Pc) if top else np.minimum(Po,Pc); u=-sg*inner
        i=int(np.flatnonzero(np.floor(X)==p["x1"])[0]); reps=gaps_for(sg*(body-line_from(O[id(p)])),i)
        if len(reps)<2: continue
        oi=order(body,i,top); r=reps[1]
        if not (oi[0]>=i and oi[1]>=199-i and 100<=i<=150): continue
        for minord in (10,):
            Ls=[k for k in range(0,i-5) if order(body,k,top)[1]>=minord and v[k]<v[i]]
        if not Ls: continue
        l=max(Ls,key=lambda k:v[k])
        n1=u[l:i+1].min(); n2=u[i:r+1].min(); neck=min(n1,n2)
        H=v[i]-max(n1,n2)
        f=dict(rep=(p["x1"],16 if top else 17) in hs, sym=abs(v[l]-v[r]), symrel=abs(v[l]-v[r])/max(H,1),
               lsh=(v[l]-n1)/max(v[i]-n1,1), rsh=(v[r]-n2)/max(v[i]-n2,1), necks=abs(n1-n2), H=H,
               tgap=abs((i-l)-(r-i)), afterR=v[r]-v[r:].max() if r<199 else 0, last=v[i]-v[199], endbelow=n2-v[199],
               rpos=199-r, b=p["bounces"], st=p["status"], S=np.log(p["strength"]))
        rows.append(f)
print(len(rows), sum(r["rep"] for r in rows))
keys=[k for k in rows[0] if k!="rep"]
for k in keys:
    a=np.array([r[k] for r in rows if r["rep"]],float); b=np.array([r[k] for r in rows if not r["rep"]],float)
    print(f"{k:8s} HS {np.round(np.percentile(a,[0,25,50,75,100]),2)}  no {np.round(np.percentile(b,[0,25,50,75,100]),2)}")
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import cross_val_predict
Xm=np.array([[r[k] for k in keys] for r in rows]); y=np.array([r["rep"] for r in rows])
pr=cross_val_predict(GradientBoostingClassifier(n_estimators=100,max_depth=2),Xm,y,cv=5,method="predict_proba")[:,1]
o=np.argsort(-pr); print("GBM top17 tp",y[o[:17]].sum(), "top30 tp", y[o[:30]].sum())
