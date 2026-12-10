"""Rank candidate (i,j) pairs; find which score puts Finviz's identified pair on top."""
import collections, numpy as np
from hz_common import windows, X
from rules import order
from pairs_common import identified_pairs
from touches import touch_clusters
from rules import gaps_for
CP=np.array([10.709,-2.519,0.609,0.342,-0.650,-1.333])
def cands(s,top,minA=10,minJ=3,recent=60):
    o=[order(s,k,top) for k in range(200)]
    I=[k for k in range(200) if min(o[k])>=minA]; J=[k for k in range(200-recent,200) if min(o[k][0],o[k][1])>=minJ or (k>=200-minJ and o[k][0]>=minJ)]
    return I,J,o
def feats(s,top,i,j,o):
    sg=1 if top else -1; a=(s[j]-s[i])/(X[j]-X[i]); ly=s[i]+a*(X-X[i]); g=sg*(s-ly)
    cb=int((g[i+1:j]<-3).sum()); ca=int((g[j+1:]<-3).sum()); near=np.abs(g[i:])<=8
    # touch clusters
    idx=np.flatnonzero(near)+i; cl=1+int((np.diff(idx)>8).sum()) if len(idx) else 0
    reps=gaps_for(g,i); Lx=600-X[i]
    if len(reps)>=2:
        tt=X[np.array(reps)]; segs=[g[a:b+1].max() for a,b in zip(reps[:-1],reps[1:])]
        ls=CP@np.r_[1,len(reps),np.log(np.diff(tt)).sum(),np.sum(np.log(np.maximum(np.array(segs),0)+1)),np.log(Lx),abs(a)]
    else: ls=-5.0
    return dict(ls=ls,nb=len(reps),cb=cb,ca=ca,cross=cb+ca,touch=cl,L=600-X[i],oi=min(o[i]),oil=o[i][0],oj=o[j][0],ojr=o[j][1],jr=199-j,slope=abs(a),dist=j-i)
SC={
 "max pred strength": lambda f:(f["ls"],),
 "-cross>6, max pred strength": lambda f:(-(f["cross"]>6),f["ls"]),
 "-ln cb, ls": lambda f:(-(f["cb"]>3),f["ls"]),
 "touch,L": lambda f:(f["touch"],f["L"]),
 "-cross,touch,L": lambda f:(-f["cross"],f["touch"],f["L"]),
 "oi+oj": lambda f:(f["oi"]+f["oj"],),
 "oj,oi": lambda f:(f["oj"],f["oi"]),
 "oi,oj": lambda f:(f["oi"],f["oj"]),
 "min(oi,oj)": lambda f:(min(f["oi"],f["oj"]),f["L"]),
 "oil": lambda f:(f["oil"],f["oj"]),
 "-cross,oi+oj": lambda f:(-f["cross"],f["oi"]+f["oj"]),
 "-ca,oj,oi": lambda f:(-f["ca"],f["oj"],f["oi"]),
 "-ca,-cb,oj,oi": lambda f:(-(f["ca"]>0),-(f["cb"]>0),f["oj"],f["oi"]),
}
hit=collections.Counter(); inset=0; n=0; rows=[]
for w in windows():
    P=identified_pairs(w)
    for top in (True,False):
        T=[(d["i"],d["j"]) for d in P if d["top"]==top]
        if not T: continue
        s=P[[d["top"] for d in P].index(top)]["body"]; n+=1
        I,J,o=cands(s,top)
        F={(i,j):feats(s,top,i,j,o) for i in I for j in J if j-i>=5}
        if not any(t in F for t in T): continue
        inset+=1
        for name,fn in SC.items():
            best=max(F,key=lambda k:fn(F[k])); hit[name]+= best in T
        for k,f in F.items(): rows.append((len(rows) and 0, inset, int(k in T), f))
print(f"windows-sides with identified pair: {n}, true pair in candidate set: {inset}")
for k,v in sorted(hit.items(),key=lambda t:-t[1]): print(f"  {k:18s} top1 {v}/{inset} = {v/inset:.3f}")
import pickle; pickle.dump(rows,open("/tmp/pairrows_"+__import__("os").environ.get("FV_SETS","1,2,3")+".pkl","wb"))
