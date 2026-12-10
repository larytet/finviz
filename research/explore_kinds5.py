import numpy as np, collections
from load import load_windows
from touches import touch_clusters
from feats import X
W = [w for w in load_windows() if w["patterns"]]
rows=[]
for w in W:
    L={(p["x1"],p["y1"],p["x2"],p["y2"]):p for p in w["patterns"] if p["kind"] in (2,3)}
    for p in w["patterns"]:
        if not 4<=p["kind"]<=11: continue
        a=L[(p["x1"],p["y1"],p["x2"],p["y2"])]; b=L[(p["x3"],p["y3"],p["x4"],p["y4"])]
        xs=max(p["x1"],p["x3"]); ra,_,_=touch_clusters(w,a); rb,_,_=touch_clusters(w,b)
        oa=sum(X[i]>=xs-1e-9 for i in ra); ob=sum(X[i]>=xs-1e-9 for i in rb)
        # bounces in overlap estimated from Finviz bounces: drop touches before xs proportionally
        rows.append((p["bounces"], a["bounces"], b["bounces"], oa, ob, len(ra), len(rb), oa+ob, max(oa,ob), p["kind"]))
a=np.array(rows)
print("n", len(a))
for name,v in (("bA+bB-1",a[:,1]+a[:,2]-1),("bA+bB-2",a[:,1]+a[:,2]-2),("overlap sum",a[:,7]),("overlap max",a[:,8]),("overlap sum-1",a[:,7]-1),("max(bA,bB)",np.maximum(a[:,1],a[:,2])),("ceil mean", np.ceil((a[:,1]+a[:,2])/2)),("floor mean",(a[:,1]+a[:,2])//2)):
    print(f"  {name:14s} exact {np.mean(v==a[:,0]):.3f}")
print(collections.Counter(zip(a[:,0]-np.maximum(a[:,1],a[:,2]), a[:,0]-a[:,7])).most_common(8))
print("pattern bounces dist", collections.Counter(a[:,0]))
