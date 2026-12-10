import numpy as np, collections
from hz_common import windows
from pairs_common import identified_pairs_px
from rules import order
C=collections.Counter()
for w in windows():
    for d in identified_pairs_px(w):
        b=d["body"]; fb=np.floor(b); top=d["top"]; i,j=d["i"],d["j"]
        C["n"]+=1
        for nm,s in (("exact",b),("floor",fb)):
            oi=order(s,i,top); oj=order(s,j,top)
            C[nm+"_i>=10"]+=min(oi)>=10; C[nm+"_j>=3"]+=min(oj)>=3 or (j>=197 and oj[0]>=3)
            C[nm+"_both"]+=min(oi)>=10 and (min(oj)>=3 or (j>=197 and oj[0]>=3))
print(dict(C))
