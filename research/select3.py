import numpy as np, itertools, collections
from load import load_windows
from feats import X, px
from explore_zig import order
from select_eval import gaps_for
W = [w for w in load_windows() if w["patterns"]]
def same(x1,y2,p): return abs(x1-p["x1"])<=6 and abs(y2-p["y2"])<=8
anchor_rules={"max anchor order":lambda d:d["oi"],"longest":lambda d:d["L"],"most touches":lambda d:(d["n"],d["L"]),"few cross, long":lambda d:(-d["ncross"],d["L"]),
              "few cross, touches":lambda d:(-d["ncross"],d["n"],d["L"]),"few cross, anchor order":lambda d:(-d["ncross"],d["oi"])}
for recent,minA,max_cross,tol in itertools.product((30,50,80),(3,10),(1,3,6),(1,3)):
    tot=0; jok=0; hit=collections.Counter()
    for w in W:
        o,c=px(w["open"],w),px(w["close"],w)
        for kind in (2,3):
            L=[p for p in w["patterns"] if p["kind"]==kind]
            if not L: continue
            tot+=1; best=max(L,key=lambda p:p["strength"]); top=kind==2
            s=np.minimum(o,c) if top else np.maximum(o,c); sg=1 if top else -1
            ords=[order(s,j,top) for j in range(200)]
            js=sorted(range(200-recent,200),key=lambda j:-ords[j][0]); 
            C=[]
            for j in js[:1]:
                for i in range(0,j-2):
                    if min(ords[i])<minA: continue
                    a=(s[j]-s[i])/(X[j]-X[i]); ly=s[i]+a*(X-X[i]); g=sg*(s-ly); nc=(g[i:]<-tol).sum()
                    if nc>max_cross: continue
                    C.append(dict(x1=int(np.floor(X[i])),y2=s[i]+a*(600-X[i]),oi=min(ords[i]),L=600-X[i],ncross=nc,n=len(gaps_for(g,i))))
            for k,f in anchor_rules.items():
                if C: d=max(C,key=f); hit[k]+=same(d["x1"],d["y2"],best)
    print(f"recent={recent} minA={minA} max_cross={max_cross} tol={tol}: "+" ".join(f"{k}={v/tot:.3f}" for k,v in hit.items()), flush=True)
