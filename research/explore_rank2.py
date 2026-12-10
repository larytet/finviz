import numpy as np, math
from hz_common import windows, X, pxw
from rules import original_lines, line_from, gaps_for
CP=np.array([10.709,-2.519,0.609,0.342,-0.650,-1.333])
ok=n=0; okb=0; okL=0
for w in windows():
    O=original_lines(w); Po,Pc=pxw(w["open"],w),pxw(w["close"],w)
    for kind in (2,3):
        Lk=[p for p in w["patterns"] if p["kind"]==kind]
        if len(Lk)!=2: continue
        pr=[]
        for p in Lk:
            i=int(np.flatnonzero(np.floor(X)==p["x1"])[0]); sg=1 if kind==2 else -1
            body=np.minimum(Po,Pc) if kind==2 else np.maximum(Po,Pc); ly=line_from(O[id(p)]); g=sg*(body-ly); reps=gaps_for(g,i)
            if len(reps)<2: pr.append(-9); continue
            t=X[np.array(reps)]; segs=[max(g[a:b+1].max(),0) for a,b in zip(reps[:-1],reps[1:])]; Lx=600-X[i]
            pr.append(CP@np.r_[1,len(reps),np.log(np.diff(t)).sum(),np.sum(np.log(np.array(segs)+1)),np.log(Lx),abs(ly[-1]-ly[i])/Lx])
        n+=1; ok+=(pr[0]>pr[1])==(Lk[0]["strength"]>Lk[1]["strength"])
        okL+=((600-Lk[0]["x1"])>(600-Lk[1]["x1"]))==(Lk[0]["strength"]>Lk[1]["strength"])
print(f"two-line windows {n}: predicted strength order correct {ok/n:.3f}; longer = stronger {okL/n:.3f}")
