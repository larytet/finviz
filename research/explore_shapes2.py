import glob, json, os, re, collections, numpy as np
B=os.path.expanduser("~/fvr/finviz_samples")
C=collections.Counter(); G=[]
for p in glob.glob(B+"/daily_*.json")+glob.glob(B+"/new_2026-12-10/daily_*.json")+glob.glob(B+"/new_2026-12-10b/daily_*.json"):
    if re.search(r"_(b\d+|t\d+)\.json$", p): continue
    w=json.load(open(p))
    L={(q["x1"],q["y1"],q["x2"],q["y2"]):q for q in w.get("patterns") or [] if q["kind"] in (2,3)}
    for q in w.get("patterns") or []:
        if 12<=q["kind"]<=15:
            base=L.get((q["x1"],q["y1"],q["x2"],q["y2"]))
            C[("has same-geometry kind2/3 line", base is not None, base["kind"] if base else None, q["kind"])]+=1
            if base:
                C[("bounces equal base", q["bounces"]==base["bounces"])]+=1; C[("status equal base", q["status"]==base["status"])]+=1
                G.append((q["kind"], q["strength"], base["bounces"], base["strength"], base["status"], 600-q["x1"]))
for k,v in sorted(C.items(), key=str): print(k, v)
G=np.array(G,float)
print("double (12/13) base bounces:", collections.Counter(G[np.isin(G[:,0],[12,13]),2])); print("multiple (14/15) base bounces:", collections.Counter(G[np.isin(G[:,0],[14,15]),2]))
for g in (1,2,3):
    m=G[:,1]==g
    if m.any(): print(f"grade {g}: n={m.sum()} median base strength {np.median(G[m,3]):.0f}, median length {np.median(G[m,5]):.0f}, status {collections.Counter(G[m,4])}")
