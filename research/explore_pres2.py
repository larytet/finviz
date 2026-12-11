import os, sys, math, json, glob, re, numpy as np
sys.path.insert(0, os.path.expanduser("~/fvr/fvtop"))
import finviz_patterns as fp
from hz_common import windows
CAP=[]
orig=fp._line_strength
def wrap(gap,line,anchor,tm):
    s=orig(gap,line,anchor,tm)
    CAP.append((line.kind,s,int((gap[anchor+1:line.second]<-10).sum()),int((gap[line.second+1:]<-10).sum()),float(gap[-1]),199-line.second,line.second-anchor,len(fp._bounce_bars(gap,anchor,line.second)),abs(line.slope),tm))
    return s
fp._line_strength=wrap
R=[]
for w in windows():
    CAP.clear(); mine=fp.detect(w["open"],w["high"],w["low"],w["close"])
    for kind in (2,3):
        f=any(q["kind"]==kind for q in w["patterns"]); cap=[c for c in CAP if c[0]==kind and c[1] is not None and c[1]>=fp.MIN_LINE_STRENGTH]
        if cap: R.append((f,)+cap[-1][1:])
R=np.array(R,float); f=R[:,0]==1
print("our line shown:",len(R),"Finviz has one too:",int(f.sum()),"Finviz none:",int((~f).sum()))
names=["strength","cb10","ca10","gap last","j age","j-i","pivots","|slope|","v"]
for k,n in enumerate(names):
    a=R[f,k+1]; b=R[~f,k+1]; print(f"{n:10s} with Finviz line median {np.median(a):.2f}  without {np.median(b):.2f}")
base=f.mean()
best=[]
for k,n in enumerate(names):
    for t in np.unique(np.percentile(R[:,k+1],np.arange(1,100))):
        for sg in (1,-1):
            keep=(R[:,k+1]*sg<=t*sg)
            acc=(keep&f).sum()+(~keep&~f).sum()
            best.append((acc/len(R),n,sg,round(t,3)))
best.sort(reverse=True); print("baseline (always show) %.4f"%base); print(best[:6])
