import glob, json, os, sys
from rules import classify, slope
d=sys.argv[1]
for p in sorted(glob.glob(d+"/daily_*.json")):
    if "_b" in os.path.basename(p): continue
    w=json.load(open(p))
    for q in w.get("patterns") or []:
        if 4<=q["kind"]<=11:
            r=(q["x1"],q["y1"],q["x2"],q["y2"]); s=(q["x3"],q["y3"],q["x4"],q["y4"]); k,w0,w1=classify(r,s,0.04)
            if k!=q["kind"]: print(w["ticker"], q, "pred", k, "sr", slope(r), "ss", slope(s), "w0", w0, "w1", w1, "ratio", w1/w0)
