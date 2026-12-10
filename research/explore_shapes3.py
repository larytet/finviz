import glob, json, os, re, collections, numpy as np
B=os.path.expanduser("~/fvr/finviz_samples")
rows=[]
for p in glob.glob(B+"/daily_*.json")+glob.glob(B+"/new_2026-12-10/daily_*.json")+glob.glob(B+"/new_2026-12-10b/daily_*.json"):
    if re.search(r"_(b\d+|t\d+)\.json$", p): continue
    w=json.load(open(p)); P=w.get("patterns") or []
    sh={(q["x1"],q["y1"],q["x2"],q["y2"]) for q in P if 12<=q["kind"]<=15}
    lv=[q["y1"] for q in P if q["kind"]==1]
    for q in P:
        if q["kind"] in (2,3) and q["y1"]==q["y2"]:
            tri=any(r["kind"] in (6,7,11) and ((r["x1"],r["y1"])==(q["x1"],q["y1"]) or (r["x3"],r["y3"])==(q["x1"],q["y1"])) for r in P)
            rows.append(((q["x1"],q["y1"],q["x2"],q["y2"]) in sh, q["bounces"], q["status"], 600-q["x1"], q["strength"], q["y1"] in lv, tri, q["kind"]))
a=np.array(rows,float); y=a[:,0]==1
print("horizontal kind 2/3 lines:", len(a), "with shape:", y.sum())
for name,k in (("bounces",1),("status",2),("in triangle/flat channel",6),("equals kind1 level",5)):
    print(f"  {name:24s} with shape {collections.Counter(a[y,k])}   without {collections.Counter(a[~y,k])}")
for name,k in (("length px",3),("strength",4)):
    print(f"  {name:24s} with shape median {np.median(a[y,k]):.0f}   without {np.median(a[~y,k]):.0f}")
best=[]
for T in range(100,601,3):
    pred=(a[:,2]>=0)&(a[:,3]<=T); best.append((np.mean(pred==y), T, int((pred&y).sum()), int((pred&~y).sum()), int((~pred&y).sum())))
best.sort(reverse=True); print("rule status>=0 and length<=T: best (acc, T, TP, FP, FN):", best[:3])
for name,Xc in (("start bar x1",600-a[:,3]),):
    pass
from sklearn.tree import DecisionTreeClassifier, export_text
F=a[:,1:5]; t=DecisionTreeClassifier(max_depth=3,min_samples_leaf=5,random_state=0).fit(F,y); print("tree acc", round(t.score(F,y),3)); print(export_text(t,feature_names=["bounces","status","length","strength"]))
