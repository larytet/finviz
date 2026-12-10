import json, glob, os, numpy as np, collections
from hz_common import X, B
from rules import order
from pairs_common import identified_pairs
R=[]
for p in sorted(glob.glob(B+"/new_2026-12-10/daily_*_b1000.json")):
    full=json.load(open(p))
    if "_error" in full or len(full["close"])<400: continue
    w=dict(full)
    for k in ("open","high","low","close","volume","date"): w[k]=full[k][-200:]
    off=len(full["close"])-200
    o,c=np.array(full["open"],float),np.array(full["close"],float)
    for d in identified_pairs(w):
        top=d["top"]; s_full=-np.maximum(o,c) if top else np.minimum(o,c)  # pixel-like: smaller = more extreme for top
        i=d["i"]; ol_win,or_win=order(d["body"],i,top)
        ol_full,_=order(s_full,i+off,True)
        R.append((i,ol_win,ol_full,or_win))
R=np.array(R); print("anchors:",len(R))
edge=R[R[:,1]==R[:,0]]  # left order capped by window start
print("anchors whose left order is capped by the window start:",len(edge))
for r in edge: print("   i %3d  left order in window %3d  in 1000-bar history %4d  right %3d"%tuple(r))
print("share of capped anchors still >=10 with history:", np.mean(edge[:,2]>=10) if len(edge) else None)
from hz_common import pxw
tot=collections.Counter()
for p in sorted(glob.glob(B+"/new_2026-12-10/daily_*_b1000.json")):
    full=json.load(open(p))
    if "_error" in full or len(full["close"])<400: continue
    off=len(full["close"])-200; o,c=np.array(full["open"],float),np.array(full["close"],float)
    for top in (True,False):
        sw=(-np.maximum(o,c) if top else np.minimum(o,c))
        win=sw[off:]
        for i in range(200):
            l,r=order(win,i,True)
            if l==i and min(l,r)>=10:
                lf,_=order(sw,i+off,True); tot["capped cands"]+=1; tot["history-confirmed >=10"]+=lf>=10; tot["history >= 2x window"]+=lf>=2*l
print(dict(tot))
