import os, json, glob, re, numpy as np, collections
from rules import X
B=os.path.expanduser("~/fvr/finviz_samples"); C=collections.Counter()
f32=np.float32
def variants(M,m,v):
    v32=np.array(v,np.float32); M3,m3=f32(M),f32(m)
    return {
     "64": (M-np.array(v,float))*300/(M-m),
     "32 (M-p)*300/(M-m)": (M3-v32)*f32(300)/(M3-m3),
     "32 (M-p)/(M-m)*300": (M3-v32)/(M3-m3)*f32(300),
     "32 (M-p)*(300/(M-m))": (M3-v32)*(f32(300)/(M3-m3)),
     "32 300-(p-m)*300/(M-m)": f32(300)-(v32-m3)*f32(300)/(M3-m3),
     "32 300-(p-m)*(300/(M-m))": f32(300)-(v32-m3)*(f32(300)/(M3-m3)),
     "64 300-(p-m)*300/(M-m)": 300-(np.array(v,float)-m)*300/(M-m),
    }
for d in ["","new_2026-12-10","new_2026-12-10b","new_2026-12-10c"]:
    for p in sorted(glob.glob(os.path.join(B,d,"*.json"))):
        if re.search(r"_(b\d+|t\d+)\.json$",p): continue
        w=json.load(open(p))
        if "_error" in w or len(w.get("close",[]))!=200 or not w.get("patterns"): continue
        M,m=w["patternsMaxRange"],w["patternsMinRange"]
        O=variants(M,m,w["open"]); Cc=variants(M,m,w["close"])
        chan={(q["x1"],q["y1"]) for q in w["patterns"] if q["kind"] in (9,10,11)}|{(q["x3"],q["y3"]) for q in w["patterns"] if q["kind"] in (9,10,11)}
        for q in w["patterns"]:
            if q["kind"] not in (2,3) or (q["x1"],q["y1"]) in chan or q["y1"]==q["y2"]: continue
            b=int(np.flatnonzero(np.floor(X)==q["x1"])[0]); C["n"]+=1
            for k in O: C[k]+= int(np.floor(O[k][b]))==q["y1"] or int(np.floor(Cc[k][b]))==q["y1"]
for k,v in C.items(): print(f"{k:28s} {v}")
