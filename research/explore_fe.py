import math, sys, numpy as np, collections
sys.path.insert(0,"..")
from hz_common import windows
from rules import X, original_lines, line_from, gaps_for
rows=[]; wid=0
for w in windows():
    wid+=1
    P={k:(w["patternsMaxRange"]-np.array(w[k],float))*300/(w["patternsMaxRange"]-w["patternsMinRange"]) for k in ("open","close")}
    Ol=original_lines(w)
    for q in w["patterns"]:
        if q["kind"] not in (2,3): continue
        top=q["kind"]==2; sg=1 if top else -1; body=np.minimum(P["open"],P["close"]) if top else np.maximum(P["open"],P["close"])
        g=sg*(body-line_from(Ol[id(q)])); i=int(np.flatnonzero(np.floor(X)==q["x1"])[0]); reps=gaps_for(g,i,tol=9)
        if len(reps)<2: continue
        d=np.diff(X[np.array(reps)]); e=[max(g[a:b+1].max(),0) for a,b in zip(reps[:-1],reps[1:])]
        rows.append([wid,math.log(q["strength"]),1,len(reps),np.log(d).sum(),np.log1p(e).sum(),math.log(600-X[i]),abs(Ol[id(q)][2]),q["kind"]==2])
A=np.array(rows,float); W=A[:,0]; y=A[:,1]; F=A[:,2:]
b=np.linalg.lstsq(F,y,rcond=None)[0]; r=y-F@b; print("pooled R2 %.3f"%(1-r.var()/y.var()), "n",len(y))
cnt=collections.Counter(W); m=np.array([cnt[x]>=2 for x in W]); print("lines in multi-line windows",m.sum(),"windows",len({x for x in W if cnt[x]>=2}))
def demean(v):
    out=v.copy()
    for k in set(W[m]): s=W==k; out[s]=v[s]-v[s].mean()
    return out[m]
yd=demean(y); Fd=np.column_stack([demean(F[:,k]) for k in range(1,F.shape[1])])
bd=np.linalg.lstsq(Fd,yd,rcond=None)[0]; rd=yd-Fd@bd
print("within-window R2 %.3f (resid std %.3f, y within std %.3f)"%(1-rd.var()/yd.var(),rd.std(),yd.std()), "coefs",np.round(bd,3))
# share of pooled residual variance that is window-level
rm=r[m]; rw=demean(r)
print("pooled residual var %.3f, within-window part %.3f -> window-level share %.2f"%(rm.var(),rw.var(),1-rw.var()/rm.var()))
# expected within share under independent per-line noise: sum over windows (k-1) / sum k
ks=[cnt[x] for x in set(W[m])]; print("expected within share for pure line noise %.2f"%(sum(k-1 for k in ks)/sum(ks)))
