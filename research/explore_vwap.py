"""Do VWAP-like series explain the ~25% of sloped lines whose start is not on the open/close? Daily proxies only (no intraday data).
Control: same test with y1 shifted by +-3 px (chance rate). Also test the line's second point (consistent bar after start)."""
import sys, glob, json, os, collections, numpy as np
X = np.arange(200)*600/199
def load(d):
    for p in sorted(glob.glob(os.path.join(d,"daily_*.json"))):
        if "_b" in os.path.basename(p): continue
        w=json.load(open(p))
        if "_error" not in w and len(w.get("close",[]))==200 and w.get("patterns"): yield w
def rvwap(tp, v, n):
    out=np.empty_like(tp)
    for i in range(len(tp)):
        a=max(0,i-n+1); out[i]=(tp[a:i+1]*v[a:i+1]).sum()/max(v[a:i+1].sum(),1e-9)
    return out
def series(w):
    o,h,l,c,v=(np.array(w[k],float) for k in ("open","high","low","close","volume")); tp=(h+l+c)/3
    S=dict(hlc3=tp, ohlc4=(o+h+l+c)/4, hl2=(h+l)/2, body_mid=(o+c)/2, vwap2=rvwap(tp,v,2), vwap3=rvwap(tp,v,3), vwap5=rvwap(tp,v,5), vwap10=rvwap(tp,v,10))
    # anchored VWAP from window start (cumulative), a common "VWAP" overlay
    S["avwap_window"]=np.cumsum(tp*v)/np.cumsum(v).clip(1e-9)
    return o,c,S
def pxw(v,w): return (w["patternsMaxRange"]-v)*300/(w["patternsMaxRange"]-w["patternsMinRange"])
start=collections.Counter(); second=collections.Counter(); n_un=n_an=0
for d in sys.argv[1:]:
    for w in load(d):
        o,c,S=series(w); po,pc=pxw(o,w),pxw(c,w); PS={k:pxw(v,w) for k,v in S.items()}
        for p in w["patterns"]:
            if p["kind"] not in (2,3) or p["y1"]==p["y2"]: continue
            i=int(np.flatnonzero(np.floor(X)==p["x1"])[0])
            anchored = np.floor(po[i])==p["y1"] or np.floor(pc[i])==p["y1"]
            grp="unanchored" if not anchored else "anchored"
            if anchored: n_an+=1
            else: n_un+=1
            for k,s in PS.items():
                for dy in (0,3,-3):
                    start[(grp,k,dy)] += np.floor(s[i])==p["y1"]+dy
                # second point: any bar j>i+1 on the line given floor intervals of y1,y2
                if not anchored:
                    t=(X-X[i])/(600-X[i]); lo=p["y1"]*(1-t)+p["y2"]*t
                    for dy in (0,3):
                        m=(s>=lo+dy-1e-9)&(s<lo+dy+1); m[:i+2]=False; second[(k,dy)]+=m.any()
print(f"sloped lines: anchored on open/close {n_an}, unanchored {n_un}")
print("start y1 = floor(series px) at the start bar; real vs chance (y1 shifted +3 / -3 px):")
for grp in ("unanchored","anchored"):
    for k in ("hlc3","ohlc4","hl2","body_mid","vwap2","vwap3","vwap5","vwap10","avwap_window"):
        n=n_un if grp=="unanchored" else n_an
        print(f"  {grp:10s} {k:13s} {start[(grp,k,0)]:4d}/{n} = {start[(grp,k,0)]/n:.3f}   chance {start[(grp,k,3)]/n:.3f} / {start[(grp,k,-3)]/n:.3f}")
print("unanchored lines: some later bar of the series lies on the line (real vs +3 px chance):")
for k in ("hlc3","ohlc4","hl2","body_mid","vwap2","vwap3","vwap5","vwap10","avwap_window"):
    print(f"  {k:13s} {second[(k,0)]/n_un:.3f} vs {second[(k,3)]/n_un:.3f}")
