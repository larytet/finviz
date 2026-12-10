import numpy as np
from hz_common import windows
from rules import pxw
D=[]
for w in windows():
    c=pxw(w["close"],w)[-1]
    for p in w["patterns"]:
        if p["kind"]==1: D.append((p["status"],abs(c-p["y1"]),c-p["y1"]))
D=np.array(D); print("n",len(D), "statuses",np.unique(D[:,0],return_counts=True))
for t1 in (9.5,10,10.5,11,12):
    for t2 in (49,50,51):
        pred=np.where(D[:,1]>t2,2,np.where(D[:,1]>t1,1,0)); print(t1,t2,"%.4f"%np.mean(pred==D[:,0]))
