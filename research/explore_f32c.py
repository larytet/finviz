import os, json, glob, re, numpy as np, collections
from rules import X
B=os.path.expanduser("~/fvr/finviz_samples"); C=collections.Counter(); f32=np.float32
FX=np.floor(X)
for d in ["","new_2026-12-10","new_2026-12-10b","new_2026-12-10c"]:
    for p in sorted(glob.glob(os.path.join(B,d,"*.json"))):
        if re.search(r"_(b\d+|t\d+)\.json$",p): continue
        w=json.load(open(p))
        if "_error" in w or len(w.get("close",[]))!=200 or not w.get("patterns"): continue
        M,m=w["patternsMaxRange"],w["patternsMinRange"]
        P64={k:(M-np.array(w[k],float))*300/(M-m) for k in ("open","close")}
        P32={k:((f32(M)-np.array(w[k],f32))*f32(300)/(f32(M)-f32(m))).astype(float) for k in ("open","close")}
        chan={(q["x1"],q["y1"]) for q in w["patterns"] if q["kind"] in (9,10,11)}|{(q["x3"],q["y3"]) for q in w["patterns"] if q["kind"] in (9,10,11)}
        for q in w["patterns"]:
            if q["kind"] not in (2,3) or (q["x1"],q["y1"]) in chan or q["y1"]==q["y2"]: continue
            i=int(np.flatnonzero(FX==q["x1"])[0]); C["n"]+=1
            for nm,P in (("64",P64),("32",P32)):
                body=np.minimum(P["open"],P["close"]) if q["kind"]==2 else np.maximum(P["open"],P["close"])
                if np.floor(body[i])!=q["y1"]: continue
                C[nm+" anchor ok"]+=1
                js=np.arange(i+2,200); pred=q["y1"]+(np.floor(body[js])-q["y1"])*(600-FX[i])/(FX[js]-FX[i])
                C[nm+" y2 via some j"]+= bool((np.floor(pred+1e-9)==q["y2"]).any())
print(dict(C))
