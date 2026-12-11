import numpy as np, math, collections
from hz_common import windows
from rules import pxw
R=[]; P=[]
for w in windows():
    M,m=w["patternsMaxRange"],w["patternsMinRange"]; pp=(M-m)/300; c=w["close"][-1]
    fl=[]
    for p in w["patterns"]:
        if p["kind"] in (2,3) and p["y1"]==p["y2"]:
            lvl=M-(p["y1"]+0.5)*pp; d=abs(c-lvl)
            R.append((math.log(p["strength"]),math.log(max(d,1e-9)/c),p["bounces"],p["kind"],math.log(max(d,1e-9)/pp)))
            fl.append((p["strength"],d,p["bounces"],p["kind"]))
    if len(fl)>=2: P.append(fl)
R=np.array(R); print("flat lines",len(R))
print("corr log S vs log(d/price) %.3f, vs log d px %.3f"%(np.corrcoef(R[:,0],R[:,1])[0,1],np.corrcoef(R[:,0],R[:,4])[0,1]))
A=np.c_[np.ones(len(R)),R[:,1],R[:,2]]; c,*_=np.linalg.lstsq(A,R[:,0],rcond=None); r=R[:,0]-A@c; print("fit log S = a + b log(d/price) + c bounces: R2 %.3f"%(1-r.var()/R[:,0].var()),np.round(c,3))
print("windows with >= 2 flat lines",len(P))
for fl in P[:15]:
    (s1,d1,b1,k1),(s2,d2,b2,k2)=fl[:2]; print("S ratio %.4f  d ratio %.4f  bounces %d/%d kinds %d/%d"%(s1/s2,d1/d2,b1,b2,k1,k2))
