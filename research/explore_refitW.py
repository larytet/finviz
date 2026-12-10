import numpy as np, glob, os, json, re
from scipy.optimize import minimize
import hz_common
from rules import pair_table, W101, W101_SET1, same
fresh={os.path.basename(p) for p in glob.glob(os.path.expanduser("~/fvr/finviz_samples/new_2026-12-10c_fresh/*.json"))}
def wins(sets,exclude_fresh=False):
    hz_common.SETS=sets
    for w in hz_common.windows():
        yield w
def build(sets,excl=False):
    D=[]
    G={"1":hz_common.B+"/daily_*.json","2":hz_common.B+"/new_2026-12-10/daily_*.json","3":hz_common.B+"/new_2026-12-10b/daily_*.json","4":hz_common.B+"/new_2026-12-10c/daily_*.json","5":hz_common.B+"/new_2026-12-10c_fresh/daily_*.json"}
    for s in sets:
        for p in sorted(glob.glob(G[s])):
            if re.search(r"_(b\d+|t\d+)\.json$",p): continue
            if excl and os.path.basename(p) in fresh: continue
            w=json.load(open(p))
            if "_error" in w or len(w.get("close",[]))!=200 or not w.get("patterns"): continue
            for kind in (2,3):
                f=[q for q in w["patterns"] if q["kind"]==kind]
                if not f: continue
                st=max(f,key=lambda q:q["strength"]); T=pair_table(w,kind,W=(0,)*9)
                if not T: D.append(None); continue
                Xg=[]; y=[]
                for t in T:
                    oi,oj=t["oi"],t["oj"]
                    Xg.append([np.log1p(t["cb"]),np.log1p(t["ca"]),t["t"],(600-3.015*t["i"])/600,np.log1p(min(oi)),np.log1p(oi[0]),np.log1p(oj[1]),(199-t["j"])/60,(t["j"]-t["i"])/200])
                    y.append(same(t["x1"],t["y2"],st))
                D.append((np.array(Xg),np.array(y)))
    return D
tr=build(["1","2","3"])+build(["4"],excl=True); te=build(["5"])
def nll(b):
    s=0
    for d in tr:
        if d is None or not d[1].any(): continue
        z=d[0]@b; m=z.max(); s-=np.log(np.exp(z[d[1]]-m).sum())-np.log(np.exp(z-m).sum())
    return s+0.01*b@b
b=minimize(nll,np.array(W101,float),method="L-BFGS-B").x
def acc(D,W): return np.mean([d is not None and d[1][np.argmax(d[0]@np.array(W))] for d in D])
print("train windows",len(tr),"fresh",len(te))
for nm,W in (("W101",W101),("W101_SET1",W101_SET1),("refit 1-3+4a",b)): print(f"{nm:14s} train {acc(tr,W):.3f} fresh {acc(te,W):.3f}")
print("refit weights",np.round(b,3).tolist())
