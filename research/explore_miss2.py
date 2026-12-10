import numpy as np, pickle, collections
from rules import same
D=pickle.load(open("/tmp/selpiv_full.pkl","rb"))
C=collections.Counter()
for d in D:
    if d is None: continue
    F,coords,f=d; st=max(f,key=lambda q:q["strength"]); flat=st["y1"]==st["y2"]
    has=any(same(c[0],c[1],st) for c in coords)
    C[("flat" if flat else "sloped", has)]+=1
    if not has and not flat:
        # nearest candidate by x1 and y2
        dx=min(abs(c[0]-st["x1"]) for c in coords); C[("sloped miss, a candidate has same x1 (+-6)",dx<=6)]+=1
for k,v in sorted(C.items(),key=str): print(k,v)
