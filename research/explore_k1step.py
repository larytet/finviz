# Which price step explains kind 1 levels, by number of units in the range
import os, sys, math, numpy as np, collections
sys.path.insert(0, os.path.expanduser("~/fvr/fvtop"))
import finviz_patterns as fp
from hz_common import windows
fr=[1/2,1/4,1/5,1/10,1/3]
res=collections.defaultdict(lambda: collections.Counter())
for w in windows():
    k1=[p for p in w["patterns"] if p["kind"]==1]
    if not k1: continue
    y=k1[0]["y1"]; h=np.array(w["high"][-200:]); l=np.array(w["low"][-200:])
    lr,hr=w["patternsMinRange"],w["patternsMaxRange"]; U=fp.nice_unit(h.max(),l.min()); N=round((hr-lr)/U); ppp=300/(hr-lr)
    res[N]["n"]+=1
    for f in fr+["Rover20","Rover24","Rover12"]:
        step=U*f if not isinstance(f,str) else (hr-lr)/int(f[5:])
        ms=np.arange(math.ceil(lr/step-1e-9)-1, math.floor(hr/step+1e-9)+2)
        rows=np.floor((hr-ms*step)*ppp+1e-9).astype(int)
        res[N][str(f)[:6]]+=y in rows
for N in sorted(res):
    r=res[N]; print(N, r["n"], {k:round(v/r["n"],2) for k,v in r.items() if k!="n"})
