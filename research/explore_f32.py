import os, json, glob, re, numpy as np, collections
from rules import X
B=os.path.expanduser("~/fvr/finviz_samples"); C=collections.Counter()
f32=np.float32
for d in ["","new_2026-12-10","new_2026-12-10b","new_2026-12-10c"]:
    for p in sorted(glob.glob(os.path.join(B,d,"*.json"))):
        if re.search(r"_(b\d+|t\d+)\.json$",p): continue
        w=json.load(open(p))
        if "_error" in w or len(w.get("close",[]))!=200 or not w.get("patterns"): continue
        M,m=w["patternsMaxRange"],w["patternsMinRange"]
        o64=(M-np.array(w["open"],float))*300/(M-m); c64=(M-np.array(w["close"],float))*300/(M-m)
        M3,m3=f32(M),f32(m); o32=(M3-np.array(w["open"],np.float32))*f32(300)/(M3-m3); c32=(M3-np.array(w["close"],np.float32))*f32(300)/(M3-m3)
        chan={(q["x1"],q["y1"]) for q in w["patterns"] if q["kind"] in (9,10,11)}|{(q["x3"],q["y3"]) for q in w["patterns"] if q["kind"] in (9,10,11)}
        for q in w["patterns"]:
            if q["kind"] not in (2,3) or (q["x1"],q["y1"]) in chan or q["y1"]==q["y2"]: continue
            b=int(np.flatnonzero(np.floor(X)==q["x1"])[0])
            a64=int(np.floor(o64[b]))==q["y1"] or int(np.floor(c64[b]))==q["y1"]
            a32=int(np.floor(o32[b]))==q["y1"] or int(np.floor(c32[b]))==q["y1"]
            C["n"]+=1; C["float64"]+=a64; C["float32"]+=a32; C["64 only"]+=a64 and not a32; C["32 only"]+=a32 and not a64
            # near-integer cases
            for v64,v32 in ((o64[b],o32[b]),(c64[b],c32[b])):
                if np.floor(v64)!=np.floor(v32): C["floor differs (some body)"]+=1
print(dict(C))
