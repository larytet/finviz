"""For unanchored lines U parallel to an opposite-kind line A in the same window: how is U's offset and start chosen?"""
import sys, glob, json, os, collections, numpy as np
X = np.arange(200)*600/199
def load(d):
    for p in sorted(glob.glob(os.path.join(d,"daily_*.json"))):
        if "_b" in os.path.basename(p): continue
        w=json.load(open(p))
        if "_error" not in w and len(w.get("close",[]))==200 and w.get("patterns"): yield w
def pxw(v,w): return (w["patternsMaxRange"]-np.asarray(v,float))*300/(w["patternsMaxRange"]-w["patternsMinRange"])
def sl(p): return (p["y2"]-p["y1"])/(p["x2"]-p["x1"])
def tol(p,q): return 1/(p["x2"]-p["x1"])+1/(q["x2"]-q["x1"])
C=collections.Counter(); E=collections.defaultdict(list); ex=[]
for d in sys.argv[1:]:
    for w in load(d):
        P={k:pxw(w[k],w) for k in ("open","close","high","low")}
        L=[p for p in w["patterns"] if p["kind"] in (2,3)]
        for u in L:
            if u["y1"]==u["y2"]: continue
            iu=int(np.flatnonzero(np.floor(X)==u["x1"])[0])
            if np.floor(P["open"][iu])==u["y1"] or np.floor(P["close"][iu])==u["y1"]: continue
            par=[a for a in L if a["kind"]!=u["kind"] and a["y1"]!=a["y2"] and abs(sl(a)-sl(u))<=tol(a,u)]
            if not par: continue
            a=par[0]; ia=int(np.flatnonzero(np.floor(X)==a["x1"])[0])
            C[("U start vs A start", "same" if u["x1"]==a["x1"] else "U later" if u["x1"]>a["x1"] else "U earlier")]+=1
            # A's exact line through its anchor (if anchored) with U's slope: y = yA(x) + off
            topU=u["kind"]==2
            ya=a["y1"]+0.5+sl(a)*(X-a["x1"]); yu=u["y1"]+0.5+sl(u)*(X-u["x1"])
            off=np.mean(yu-ya)
            for sname,s in (("body",np.minimum(P["open"],P["close"]) if topU else np.maximum(P["open"],P["close"])),("close",P["close"]),("extreme",P["high"] if topU else P["low"])):
                for frm,i0 in (("from A start",ia),("from U start",iu),("whole window",0)):
                    dev=s[i0:]-ya[i0:]; ext=dev.min() if topU else dev.max()
                    E[(sname,frm)].append(abs(ext-off))
            ex.append((w["ticker"],u["kind"],u["x1"],a["x1"],round(off,1)))
print(sorted(C.items()))
for k,v in sorted(E.items(), key=lambda t: np.median(t[1])):
    v=np.array(v); print(f"  U offset = extreme of {k[0]:7s} {k[1]:13s}: |err| median {np.median(v):5.2f}  share<=1px {np.mean(v<=1):.2f}  <=2px {np.mean(v<=2):.2f}")
print(ex[:12])
