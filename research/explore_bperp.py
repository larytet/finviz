import numpy as np, itertools
from hz_common import windows
from rules import X
from pairs_common import identified_pairs_px
import os, sys
sys.path.insert(0, os.path.expanduser("~/fvr/fvtop"))
import finviz_patterns as fp
L=[]
for w in windows():
    for d in identified_pairs_px(w):
        p=d["p"]; top=d["top"]; sg=1 if top else -1; i,j=d["i"],d["j"]; b=np.floor(d["body"])
        a=(b[j]-b[i])/(np.floor(X[j])-np.floor(X[i])); ly=b[i]+a*(np.floor(X)-np.floor(X[i]))
        L.append((p["bounces"],i,j,sg*(b-ly),a))
base=np.mean([len(fp._bounce_bars(g,i,j))==bt for bt,i,j,g,a in L]); print("lines",len(L),"current rule %.4f"%base)
for pw in (0.5,1.0,2.0):
    ok=np.mean([len(fp._bounce_bars(g/np.sqrt(1+(a)**2)**pw,i,j))==bt for bt,i,j,g,a in L]); print("perpendicular^%.1f %.4f"%(pw,ok))
# slope bins accuracy
import collections
C=collections.defaultdict(lambda:[0,0])
for bt,i,j,g,a in L:
    k=min(int(abs(a)/0.25),4); C[k][0]+=len(fp._bounce_bars(g,i,j))==bt; C[k][1]+=1
print({k*0.25:(round(v[0]/v[1],3),v[1]) for k,v in sorted(C.items())})
