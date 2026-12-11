import numpy as np, math, collections
from hz_common import windows
from rules import nice_unit, X, order, gaps_for
rows=[]
for w in windows():
    M,m=w["patternsMaxRange"],w["patternsMinRange"]; U=nice_unit(max(w["high"]),min(w["low"])); pp=(M-m)/300
    o=(M-np.array(w["open"],float))/pp; c=(M-np.array(w["close"],float))/pp
    for kind in (2,3):
        f=[p for p in w["patterns"] if p["kind"]==kind]
        if not f: continue
        st=max(f,key=lambda p:p["strength"]); flat=st["y1"]==st["y2"]
        top=kind==2; sg=1 if top else -1; b=np.minimum(o,c) if top else np.maximum(o,c)
        best=collections.Counter()
        ks=np.arange(math.floor(m/(U/2)),math.ceil(M/(U/2))+1)
        for k in ks:
            y=(M-k*U/2)/pp
            if sg*(c[-1]-y)<0: continue   # level must be on the intact side of the last close
            g=sg*(b-y)
            if (g<-3).sum()>6: continue        # level broken by bodies too often
            for tol in (3,6,9):
                n=len(gaps_for(g,0,tol=tol)); best[tol]=max(best[tol],n)
            # touches by major swings only
            sw=[j for j in range(200) if min(order(b,j,top))>=10 and abs(g[j])<=6]; best["sw"]=max(best["sw"],len(sw))
        rows.append((flat,best))
y=np.array([r[0] for r in rows]); print("window-kinds",len(y),"flat strongest",y.sum())
for key in (3,6,9,"sw"):
    v=np.array([r[1][key] for r in rows]); print(f"key {key}: flat mean {v[y].mean():.2f}, sloped mean {v[~y].mean():.2f}")
    for N in range(1,8):
        pred=v>=N; tp=(pred&y).sum(); print(f"   >= {N}: predicted flat {pred.sum():4d}, true flat among them {tp:3d}, recall {tp/y.sum():.2f}, precision {tp/max(pred.sum(),1):.2f}")
