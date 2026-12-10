import numpy as np, collections
from load import load_windows
from explore_kinds3 import classify, slope, yat
W = [w for w in load_windows() if w["patterns"]]
print("2-line patterns per window:", collections.Counter(sum(4<=p["kind"]<=11 for p in w["patterns"]) for w in W))
rows=[]
for w in W:
    R=[p for p in w["patterns"] if p["kind"]==2]; S=[p for p in w["patterns"] if p["kind"]==3]
    rep={((p["x1"],p["y1"],p["x2"],p["y2"]),(p["x3"],p["y3"],p["x4"],p["y4"])) for p in w["patterns"] if 4<=p["kind"]<=11}
    for pr in R:
        for ps in S:
            r=(pr["x1"],pr["y1"],pr["x2"],pr["y2"]); s=(ps["x1"],ps["y1"],ps["x2"],ps["y2"])
            k,w0,w1=classify(r,s,0.04)
            if k in (None,0): continue
            ov=600-max(r[0],s[0]); span=600-min(r[0],s[0])
            sr,ss=slope(r),slope(s)
            apex = max(r[0],s[0]) + w0/((w0-w1)/(600-max(r[0],s[0]))) if w0>w1 else 1e9
            rows.append(((r,s) in rep, ov/span, abs(r[0]-s[0]), w1, w0, apex, pr["status"], ps["status"], len(R), len(S), pr["strength"]==max(x["strength"] for x in R), ps["strength"]==max(x["strength"] for x in S), k))
a=np.array(rows,float)
for name,i in (("overlap ratio",1),("|x1-x3|",2),("width end",3),("width start",4),("apex x",5),("status r",6),("status s",7)):
    print(f"{name:12s} reported median {np.median(a[a[:,0]==1,i]):8.2f} [{a[a[:,0]==1,i].min():.2f},{a[a[:,0]==1,i].max():.2f}]   not {np.median(a[a[:,0]==0,i]):8.2f} [{a[a[:,0]==0,i].min():.2f},{a[a[:,0]==0,i].max():.2f}]")
for b in (0,1):
    m=a[:,0]==b; print("reported" if b else "not", "both strongest", np.mean(a[m,10]*a[m,11]).round(2), "n",m.sum())
from sklearn.tree import DecisionTreeClassifier, export_text
F=a[:,1:]; t=DecisionTreeClassifier(max_depth=3,min_samples_leaf=5,random_state=0).fit(F,a[:,0]); print("tree acc", t.score(F,a[:,0]))
print(export_text(t,feature_names=["ovr","dx1","w1","w0","apex","st_r","st_s","nR","nS","r_best","s_best","kind"]))
