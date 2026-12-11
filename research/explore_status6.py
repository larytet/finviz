import numpy as np
exec(open("explore_status2.py").read().split("S=[r[0]")[0])
from rules import original_lines
S=[r[0] for r in rows]; V=[];V2=[]
for r in rows:
    p,w=r[6],r[7]; O=original_lines(w); x0,y0,b=O[id(p)]; sg=1 if p["kind"]==2 else -1; c=pxw(w["close"],w)[-1]
    V.append(sg*(c-(y0+b*(600-x0)))); V2.append(sg*(c-p["y2"]))
for nm,v in (("orig end",V),("drawn y2",V2)):
    a,t=best_acc(v,S); print(nm,"best %.4f"%a,np.round(np.array(t,float),2).tolist())
    for th in ((-50,-12,10,50),(-50,-10,10,50),(-50,-11,10,50),(-50,-10.5,10.5,50)):
        pred=np.full(len(v),-2)
        for x in th: pred+=(np.array(v)>x)
        print("  ",th,"%.4f"%np.mean(pred==np.array(S)))
