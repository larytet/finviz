import os, sys, math, numpy as np, collections
sys.path.insert(0, os.path.expanduser("~/fvr/fvtop"))
import finviz_patterns as fp
from hz_common import windows, pxw
out=[]
for w in windows():
    k1=[p for p in w["patterns"] if p["kind"]==1]
    if not k1: continue
    p=k1[0]; y=p["y1"]; o,h,l,c=(np.array(w[k][-200:],float) for k in ("open","high","low","close"))
    lr,hr=w["patternsMinRange"],w["patternsMaxRange"]; U=fp.nice_unit(h.max(),l.min()); N=round((hr-lr)/U); ppp=300/(hr-lr)
    ms=np.arange(math.ceil(lr/(U/2))-1, math.floor(hr/(U/2))+2); rows=np.floor((hr-ms*U/2)*ppp+1e-9).astype(int)
    if y in rows: continue
    price=hr-y/ppp; cpx=pxw(c,w); op=pxw(o,w)
    top=np.minimum(op,cpx); bot=np.maximum(op,cpx)
    dbody=np.min(np.minimum(np.abs(top-y),np.abs(bot-y))); 
    out.append((w.get("ticker"),N,y,round(price,3),U,"d_grid",int(np.min(np.abs(rows-y))),"d_close",round(cpx[-1]-y,1),"d_body",round(dbody,1),"st",p["status"],"S",round(p["strength"])))
for r in out: print(r)
print(len(out))
