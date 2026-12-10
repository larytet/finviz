import glob, json, os, re, collections
B=os.path.expanduser("~/fvr/finviz_samples")
C=collections.Counter(); ex=collections.defaultdict(list)
for p in glob.glob(B+"/daily_*.json")+glob.glob(B+"/new_2026-12-10/daily_*.json")+glob.glob(B+"/new_2026-12-10b/daily_*.json"):
    if re.search(r"_(b\d+|t\d+)\.json$", p): continue
    w=json.load(open(p))
    for q in w.get("patterns") or []:
        if q["kind"]>=12:
            C[(q["kind"], q["strength"]==int(q["strength"]), q["strength"]==q["bounces"])]+=1
            ex[q["kind"]].append((w["ticker"], q["strength"], q["bounces"], q["status"], q["x1"],q["y1"],q["x2"],q["y2"],q["x3"],q["y3"],q["x4"],q["y4"]))
for k,v in sorted(C.items()): print("kind, strength integer, strength==bounces:", k, v)
for k in sorted(ex): print(k, ex[k][:4])
