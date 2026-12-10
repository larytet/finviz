import numpy as np
from hz_common import windows
R=[]
for w in windows():
    M,m=w["patternsMaxRange"],w["patternsMinRange"]; pp=(M-m)/300
    o,c=np.array(w["open"],float),np.array(w["close"],float)
    labs=[q for q in w["patterns"] if 12<=q["kind"]<=15]
    for p in w["patterns"]:
        if p["kind"] not in (2,3) or p["y1"]!=p["y2"]: continue
        top=p["kind"]==2; lvl=M-(p["y1"]+0.5)*pp
        d=((np.maximum(o,c).max()-lvl) if top else (lvl-np.minimum(o,c).min()))/pp
        dw=((max(w["high"])-lvl) if top else (lvl-min(w["low"])))/pp
        lab=[q["kind"] for q in labs if (q["x1"],q["y1"])==(p["x1"],p["y1"])]
        R.append((bool(lab),round(d,1),round(dw,1),600-p["x1"],p["bounces"],lab,p["strength"]))
R.sort(key=lambda r:r[1])
print("labelled: d body percentiles",np.percentile([r[1] for r in R if r[0]],[0,50,95,100]),"len max",max(r[3] for r in R if r[0]))
print("unlabelled with d<=16 and len<=400:")
for r in R:
    if not r[0] and r[1]<=16 and r[3]<=400 and r[4]>=2: print(r)
print("labelled outside rule:")
for r in R:
    if r[0] and not (r[1]<=16 and r[3]<=400): print(r)
