"""Kinds 4-11 vs slopes of the component lines (pixel space, slope sign flipped so up = positive)."""
import numpy as np, collections
from load import load_windows
W = [w for w in load_windows() if w["patterns"]]
rows=[]
for w in W:
    for p in w["patterns"]:
        if 4<=p["kind"]<=11:
            sr=-(p["y2"]-p["y1"])/(p["x2"]-p["x1"]); ss=-(p["y4"]-p["y3"])/(p["x4"]-p["x3"])
            # gap at right edge and at later start
            xs=max(p["x1"],p["x3"])
            yr=lambda x: p["y1"]+(p["y2"]-p["y1"])*(x-p["x1"])/(p["x2"]-p["x1"]); ys=lambda x: p["y3"]+(p["y4"]-p["y3"])*(x-p["x3"])/(p["x4"]-p["x3"])
            rows.append((p["kind"], sr, ss, ys(xs)-yr(xs), ys(600)-yr(600), w["ticker"]))
names={4:"wedge up",5:"wedge down",6:"tri asc",7:"tri desc",8:"wedge",9:"channel up",10:"channel down",11:"channel"}
for k in range(4,12):
    r=[x for x in rows if x[0]==k]
    if not r: continue
    a=np.array([x[1:5] for x in r],float)
    print(f"kind {k:2d} {names[k]:12s} n={len(r):3d} slope_res [{a[:,0].min():+.3f},{a[:,0].max():+.3f}] slope_sup [{a[:,1].min():+.3f},{a[:,1].max():+.3f}]  width start->end median {np.median(a[:,2]):.0f}->{np.median(a[:,3]):.0f}  ratio end/start [{(a[:,3]/a[:,2]).min():.2f},{(a[:,3]/a[:,2]).max():.2f}]")
import pickle; pickle.dump(rows, open("/tmp/kinds.pkl","wb"))
from sklearn.tree import DecisionTreeClassifier, export_text
A=np.array([[x[1],x[2],x[1]-x[2],x[4]/x[3], abs(x[1])+abs(x[2])] for x in rows]); y=[x[0] for x in rows]
t=DecisionTreeClassifier(max_depth=4,random_state=0).fit(A,y); print("tree train acc", t.score(A,y)); print(export_text(t,feature_names=["sr","ss","sr-ss","wratio","sumabs"]))
