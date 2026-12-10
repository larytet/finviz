"""x = bar*600/199 hypothesis: x1 = floor or round of it? then anchor/pair errors."""
import numpy as np, collections
from load import load_windows
W = [w for w in load_windows() if w["patterns"]]
def px(v, w): return (w["patternsMaxRange"] - np.asarray(v, float)) * 300.0 / (w["patternsMaxRange"] - w["patternsMinRange"])
bars = np.arange(200); X = bars*600/199
fl=rd=0; n=0
for w in W:
    for p in w["patterns"]:
        if p["kind"] in (2,3):
            n+=1; fl += np.any(np.floor(X)==p["x1"]); rd += np.any(np.round(X)==p["x1"])
print(f"x1 in floor(b*600/199): {fl}/{n}   in round(): {rd}/{n}")
for series in ("body","close","extreme"):
    errs=[]; anc=[]
    for w in W:
        o,c,h,l = (np.asarray(w[k],float) for k in ("open","close","high","low"))
        for p in w["patterns"]:
            if p["kind"] not in (2,3): continue
            v = {"body": np.maximum(o,c) if p["kind"]==2 else np.minimum(o,c), "close": c, "extreme": h if p["kind"]==2 else l}[series]
            s = px(v, w)
            i = int(np.flatnonzero(np.floor(X)==p["x1"])[0]) if np.any(np.floor(X)==p["x1"]) else int(round(p["x1"]*199/600))
            anc.append(s[i]-p["y1"])
            best=1e9
            for j in range(i+1,200):
                a=(s[j]-s[i])/(X[j]-X[i])
                e=max(abs(s[i]+a*(X[i]-X[i])-p["y1"]), abs(s[i]+a*(600-X[i])-p["y2"]))
                best=min(best,e)
            errs.append(best)
    e=np.array(errs); a=np.array(anc)
    print(f"{series:7s}: anchor s-y1: share in [0,1) {((a>=0)&(a<1)).mean():.2f}  |.|<=0.5 {(np.abs(a)<=0.5).mean():.2f}; best pair endpoint err median {np.median(e):.2f} share<=0.5 {(e<=0.5).mean():.2f} <=1 {(e<=1).mean():.2f}")
