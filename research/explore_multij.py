import numpy as np, collections
from hz_common import windows, X
from rules import order, pxw, same, gaps_for
CP=np.array([10.709,-2.519,0.609,0.342,-0.650,-1.333])
exec(open("explore_two9.py").read().split("C=collections.Counter()")[0])
def predS(s,sg,i,j):
    ly=ok(s,sg,i,j)[1]; g=sg*(s-ly); reps=gaps_for(g,i)
    if len(reps)<2: return -9,len(reps)
    t=X[np.array(reps)]; segs=[max(g[a:b+1].max(),0) for a,b in zip(reps[:-1],reps[1:])]; Lx=600-X[i]
    return CP@np.r_[1,len(reps),np.log(np.diff(t)).sum(),np.sum(np.log(np.array(segs)+1)),np.log(Lx),abs(ly[-1]-ly[i])/Lx], len(reps)
R=collections.Counter(); n=0
for w in windows():
    for kind in (2,3):
        Lk=[p for p in w["patterns"] if p["kind"]==kind]
        if not Lk: continue
        best=max(Lk,key=lambda p:p["strength"]); s,top,sg,o=setup(w,kind); n+=1
        for (Lm,K) in ((15,8),(10,5),(5,3)):
            J=[k for k in range(199,139,-1) if o[k][0]>=Lm and o[k][1]>=K]
            C=[]
            for r,j in enumerate(J):
                i=first_i(s,sg,o,j)
                if i is None: continue
                ps,nb=predS(s,sg,i,j); fx=L_(s,sg,i,j); C.append(dict(r=r,j=j,i=i,ps=ps,nb=nb,x1=fx[0],y2=fx[1],L=j-i,oj=min(o[j])))
            if not C: continue
            for nm,key in (("latest",lambda c:-c["r"]),("max pred strength",lambda c:c["ps"]),("max bounces, latest",lambda c:(c["nb"],-c["r"])),("longest",lambda c:600-c["x1"]),("max j order",lambda c:c["oj"]),("ps+ recency",lambda c:c["ps"]-0.5*c["r"])):
                b=max(C,key=key); R[(Lm,K,nm)]+=same(b["x1"],b["y2"],best)
            R[(Lm,K,"any candidate = strongest (oracle)")]+=any(same(c["x1"],c["y2"],best) for c in C)
for k,v in sorted(R.items(),key=lambda t:-t[1]): print(f"  {str(k):60s} {v/n:.3f}")
