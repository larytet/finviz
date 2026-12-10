"""Stale-geometry hypothesis: a line computed k trading days ago, on the window ending k bars earlier, in THAT window's pixel frame.
Bar b of today's window sat at x = X[b+k] then; range = nice_range of that window (approximated with today's bars 0..199-k; exact for the 20
tickers with 1000 bars). Test whether the start lands exactly on floor(open|close px) of a bar, vs chance (y1 +-3 px)."""
import sys, glob, json, os, collections, numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import finviz_patterns as fp
X = np.arange(200)*600/199
def load(d):
    for p in sorted(glob.glob(os.path.join(d,"daily_*.json"))):
        if "_b" in os.path.basename(p): continue
        w=json.load(open(p))
        if "_error" not in w and len(w.get("close",[]))==200 and w.get("patterns"):
            long=p.replace(".json","_b1000.json")
            alt=os.path.join(d,"new_2026-12-10",os.path.basename(p).replace(".json","_b1000.json"))
            for q in (long,alt):
                if os.path.exists(q):
                    L=json.load(open(q))
                    if "_error" not in L and L["date"][-1]==w["date"][-1]: w["_long"]=L
            yield w
res=collections.Counter(); n=collections.Counter()
for d in sys.argv[1:]:
    for w in load(d):
        o,h,l,c=(np.array(w[k],float) for k in ("open","high","low","close"))
        if "_long" in w:
            L=w["_long"]; lo_,hi_,lo2,lh=(np.array(L[k],float) for k in ("open","high","low","close"))
        for p in w["patterns"]:
            if p["kind"] not in (2,3) or p["y1"]==p["y2"]: continue
            i=int(np.flatnonzero(np.floor(X)==p["x1"])[0])
            M,m=w["patternsMaxRange"],w["patternsMinRange"]; f=lambda v:(M-v)*300/(M-m)
            anch=np.floor(f(o[i]))==p["y1"] or np.floor(f(c[i]))==p["y1"]
            g=("unanchored" if not anch else "anchored")+(" (exact range)" if "_long" in w else "")
            n[g]+=1
            for k in range(0,11):
                if "_long" in w:
                    H=np.array(L["high"],float)[-200-k:len(L["high"])-k]; Lw=np.array(L["low"],float)[-200-k:len(L["low"])-k]
                else:
                    H,Lw=h[:200-k],l[:200-k]
                rlo,rhi=fp.nice_range(H.max(),Lw.min()); g2=lambda v:(rhi-v)*300/(rhi-rlo)
                b=i-k     # bar at frame position i was today's bar i-k
                if b<0: continue
                for dy in (0,3,-3):
                    res[(g,k,dy)]+= np.floor(g2(o[b]))==p["y1"]+dy or np.floor(g2(c[b]))==p["y1"]+dy
for g in sorted(n):
    print(f"== {g}: {n[g]}")
    for k in range(0,11):
        print(f"  shift k={k:2d}: start on open/close {res[(g,k,0)]/n[g]:.3f}   chance {res[(g,k,3)]/n[g]:.3f} / {res[(g,k,-3)]/n[g]:.3f}")
