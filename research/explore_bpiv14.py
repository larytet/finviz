import numpy as np, os, sys, collections
sys.path.insert(0, os.path.expanduser("~/fvr/fvtop"))
import finviz_patterns as fp
from hz_common import windows
from rules import X, pxw, order
R=collections.defaultdict(list)
for w in windows():
    P={k:pxw(w[k],w) for k in ("open","close")}
    for p in w["patterns"]:
        if p["kind"] not in (2,3) or p["y1"]==p["y2"]: continue
        if any(q["kind"] in (9,10,11) and ((q["x1"],q["y1"])==(p["x1"],p["y1"]) or (q["x3"],q["y3"])==(p["x1"],p["y1"])) for q in w["patterns"]): continue
        i=int(np.flatnonzero(np.floor(X)==p["x1"])[0]); top=p["kind"]==2; sg=1 if top else -1
        body=np.minimum(P["open"],P["close"]) if top else np.maximum(P["open"],P["close"]); b=np.floor(body)
        if b[i]!=p["y1"]: continue
        js=np.arange(i+2,200); xi=np.floor(X[i]); pred=p["y1"]+(b[js]-p["y1"])*(600-xi)/(np.floor(X[js])-xi)
        cj=list(js[np.floor(pred+1e-9)==p["y2"]])
        if len(cj)<2: continue
        res={}
        for j in cj:
            a=(b[j]-b[i])/(np.floor(X[j])-xi); g=sg*(b-(b[i]+a*(np.floor(X)-xi)))
            res[j]=max(2,len(fp._bounce_bars(g,i,j)))==p["bounces"]
        ords={j:min(order(body,j,top)) for j in cj}
        R["extreme"].append(res[max(cj,key=lambda k:ords[k])]); R["earliest"].append(res[cj[0]]); R["latest"].append(res[cj[-1]])
        R["any"].append(any(res.values())); R["all"].append(all(res.values()))
        R["latest pivot>=3"].append(res[max([k for k in cj if ords[k]>=3] or cj)])
        R["earliest pivot>=3"].append(res[min([k for k in cj if ords[k]>=3] or cj)])
        R["gap: no j (j=-1)"].append(max(2,len(fp._bounce_bars(sg*(b-(b[i]+((b[cj[0]]-b[i])/(np.floor(X[cj[0]])-xi))*(np.floor(X)-xi))),i,-1)))==p["bounces"])
for k,v in R.items(): print(f"{k:20s} n {len(v):4d} acc {np.mean(v):.3f}")
