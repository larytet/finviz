import numpy as np, collections
from hz_common import windows
from rules import X, order
C=collections.Counter(); D=[]
for w in windows():
    M,m=w["patternsMaxRange"],w["patternsMinRange"]; pp=(M-m)/300
    o=(M-np.array(w["open"],float))/pp; c=(M-np.array(w["close"],float))/pp
    for p in w["patterns"]:
        if p["kind"] not in (2,3) or p["y1"]!=p["y2"]: continue
        top=p["kind"]==2; sg=1 if top else -1; b=np.minimum(o,c) if top else np.maximum(o,c)
        y=p["y1"]+0.5; g=sg*(b-y); i=int(np.flatnonzero(np.floor(X)==p["x1"])[0]); C["n"]+=1
        for tol_c in (3,6,10):
            cr=np.flatnonzero(g[:i]<-tol_c); last=cr[-1] if len(cr) else -1
            for tol_t in (6,9,12):
                t=np.flatnonzero((np.abs(g)<=tol_t)&(np.arange(200)>last))
                f=t[0] if len(t) else -1
                C[(tol_c,tol_t)]+=f==i; C[(tol_c,tol_t,"+-2")]+=abs(f-i)<=2
        oi=order(b,i,top); C["anchor swing>=10"]+=min(oi)>=10; C["anchor swing>=5"]+=min(oi)>=5
        C["after_start_crossings_gt3"]+=int((g[i+1:]<-3).sum())>0
        # bars between previous crossing and start
        cr=np.flatnonzero(g[:i]<-3); D.append(i-(cr[-1] if len(cr) else -1))
n=C["n"]; print("flat lines",n)
for k,v in sorted(C.items(),key=lambda kv:-kv[1]):
    if k!="n": print(k, f"{v/n:.3f}")
print("bars from last crossing to start, pct", np.percentile(D,[10,25,50,75,90]))
