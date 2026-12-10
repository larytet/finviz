"""Parallel unanchored pairs: (1) are they reported as two-line patterns, which kind? (2) slope-averaging test:
offset o = anchor price px (open or close of the start bar) - y1; averaging implies o_r/L_r + o_s/L_s ~ 0 for SOME anchor choice.
Control: pair each line's offset with the offset of an unrelated unanchored line."""
import sys, glob, json, os, collections, numpy as np
X = np.arange(200)*600/199
rng=np.random.default_rng(2)
def load(d):
    for p in sorted(glob.glob(os.path.join(d,"daily_*.json"))):
        if "_b" in os.path.basename(p): continue
        w=json.load(open(p))
        if "_error" not in w and len(w.get("close",[]))==200 and w.get("patterns"): yield w
def pxw(v,w): return (w["patternsMaxRange"]-np.asarray(v,float))*300/(w["patternsMaxRange"]-w["patternsMinRange"])
def sl(p): return (p["y2"]-p["y1"])/(p["x2"]-p["x1"])
def info(w,p):
    i=int(np.flatnonzero(np.floor(X)==p["x1"])[0]); o,c=pxw(w["open"],w)[i],pxw(w["close"],w)[i]
    return np.floor(o)==p["y1"] or np.floor(c)==p["y1"], [o-(p["y1"]+0.5), c-(p["y1"]+0.5)], 600-X[i]
pairs=[]; kinds=collections.Counter(); allun=[]
for d in sys.argv[1:]:
    for w in load(d):
        I={id(p):info(w,p) for p in w["patterns"] if p["kind"] in (2,3) and p["y1"]!=p["y2"]}
        for p in w["patterns"]:
            if id(p) in I and not I[id(p)][0]: allun.append(I[id(p)])
        R=[p for p in w["patterns"] if p["kind"]==2 and id(p) in I and not I[id(p)][0]]
        S=[p for p in w["patterns"] if p["kind"]==3 and id(p) in I and not I[id(p)][0]]
        for r in R:
            for s in S:
                if abs(sl(r)-sl(s))<=1/(600-r["x1"])+1/(600-s["x1"]):
                    k=[q["kind"] for q in w["patterns"] if 4<=q["kind"]<=11 and (q["x1"],q["y1"],q["x3"],q["y3"])==(r["x1"],r["y1"],s["x1"],s["y1"])]
                    kinds[k[0] if k else "no 2-line pattern"]+=1
                    pairs.append((I[id(r)],I[id(s)]))
print("pairs", len(pairs), "reported as:", kinds)
def score(a,b):
    return min(abs(oa/a[2]+ob/b[2])*max(a[2],b[2]) for oa in a[1] for ob in b[1])   # px-equivalent mismatch
real=np.array([score(a,b) for a,b in pairs]); ctrl=np.array([score(a,allun[rng.integers(len(allun))]) for a,b in pairs])
print("mismatch px  real median %.2f, share<=1: %.2f, <=2: %.2f" % (np.median(real), np.mean(real<=1), np.mean(real<=2)))
print("             ctrl median %.2f, share<=1: %.2f, <=2: %.2f" % (np.median(ctrl), np.mean(ctrl<=1), np.mean(ctrl<=2)))
print("offsets (px) of pair lines, best anchor:", [ (round(min(a[1],key=abs),1), round(min(b[1],key=abs),1)) for a,b in pairs[:12]])
