import numpy as np, collections
from hz_common import windows
C=collections.Counter(); n=0; R=[]
for w in windows():
    for kind in (2,3):
        Lk=[p for p in w["patterns"] if p["kind"]==kind]
        if len(Lk)!=2: continue
        n+=1; a,b=sorted(Lk,key=lambda p:p["x1"])
        fa,fb=a["y1"]==a["y2"],b["y1"]==b["y2"]
        C[f"flat: earlier {fa}, later {fb}"]+=1
        sa,sb=(a["y2"]-a["y1"])/(600-a["x1"]),(b["y2"]-b["y1"])/(600-b["x1"])
        C["same slope sign" ]+= np.sign(round(sa,3))==np.sign(round(sb,3))
        C["stronger is the longer"]+= (a["strength"]>=b["strength"])
        C["more bounces is the stronger"]+= ((a["bounces"]>b["bounces"])==(a["strength"]>b["strength"])) if a["bounces"]!=b["bounces"] else 0
        # at x=600 which one is closer to last close?
        R.append((a["x1"],b["x1"],a["y2"]-b["y2"],sa,sb,a["strength"],b["strength"],a["bounces"],b["bounces"],a.get("status"),b.get("status")))
        # does one appear in a 2-line pattern (kinds 4-11)?
print(n); [print(f"  {k:36s} {v}") for k,v in sorted(C.items())]
R=np.array([r[:9] for r in R],float)
print("x1 earlier/later median", np.median(R[:,0]),np.median(R[:,1])," |y2 diff| median",np.median(abs(R[:,2])))
print("y2 diff quantiles (earlier - later, px):",np.percentile(R[:,2],[10,25,50,75,90]))
print("status pairs:",collections.Counter((r[9],r[10]) for r in [tuple(x) for x in []]))
