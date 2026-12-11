import os, sys, math, numpy as np, collections
sys.path.insert(0, os.path.expanduser("~/fvr/fvtop"))
import finviz_patterns as fp
from hz_common import windows
from rules import nice_unit
rows=[]
for w in windows():
    k1=[q for q in w["patterns"] if q["kind"]==1]
    if not k1 or not k1[0].get("strength"): continue
    o=np.array(w["open"][-200:],float); c=np.array(w["close"][-200:],float)
    M,m=w["patternsMaxRange"],w["patternsMinRange"]; pp=300/(M-m); U=nice_unit(max(w["high"][-200:]),min(w["low"][-200:]))
    y=k1[0]["y1"]+0.5; tops,bots=(M-np.maximum(o,c))*pp,(M-np.minimum(o,c))*pp; cp=(M-c)*pp; v=max(np.abs(np.diff(cp)).mean(),1e-6)
    gR=tops-y; gS=y-bots
    pr=fp._bounce_bars(gR,0,-1) if (np.abs(gR)<=7).any() else []
    ps=fp._bounce_bars(gS,0,-1) if (np.abs(gS)<=7).any() else []
    def ls(g,p):
        if len(p)<2: return None
        return fp._log_strength_of(g,p,p[0],v,0.0)
    lr,lsu=ls(gR,pr),ls(gS,ps)
    near=int((np.minimum(np.abs(gR),np.abs(gS))<=3).sum())
    votes=0
    for k in range(200):
        for val,top in ((np.maximum(o,c)[k],True),(np.minimum(o,c)[k],False)):
            s=-np.maximum(o,c) if top else np.minimum(o,c)
            if min(fp.extremity(s,k,True))>=15 and abs((M-val)*pp-y)<=U/4*pp: votes+=1
    rows.append(dict(S=math.log(k1[0]["strength"]),nr=len(pr),ns=len(ps),lr=lr if lr is not None else np.nan,lsu=lsu if lsu is not None else np.nan,near=near,votes=votes,
                     dist=abs(cp[-1]-y)/v,logv=math.log(v),span=(max(pr+ps)-min(pr+ps))/200 if pr+ps else 0,first=(min(pr+ps)/200 if pr+ps else 1)))
y=np.array([r["S"] for r in rows]); print("n",len(y),"log strength mean %.2f sd %.2f"%(y.mean(),y.std()))
def fit(names,tf=lambda r,n:r[n]):
    A=np.array([[1]+[tf(r,n) for n in names] for r in rows],float); A=np.nan_to_num(A,nan=0.0)
    c,*_=np.linalg.lstsq(A,y,rcond=None); res=y-A@c; return 1-res.var()/y.var(), np.mean(np.abs(res)<=math.log(2)), np.round(c,3)
for names in (["nr","ns"],["votes"],["near"],["nr","ns","votes","near"],["nr","ns","votes","near","dist","logv","span","first"]):
    r2,w2,c=fit(names); print(f"{'+'.join(names):40s} R2 {r2:.3f} within x2 {w2:.3f}",c.tolist())
A=[r for r in rows if not np.isnan(r["lr"]) or not np.isnan(r["lsu"])]
mx=np.array([np.nanmax([r["lr"],r["lsu"]]) for r in A]); yy=np.array([r["S"] for r in A])
print("max two-sided pivot log strength: n",len(A),"corr %.3f"%np.corrcoef(mx,yy)[0,1])
print("constant (median) within x2: %.3f"%np.mean(np.abs(y-np.median(y))<=math.log(2)))
print("median strength %.1f"%math.exp(np.median(y)))
def l1(names):
    A=np.nan_to_num(np.array([[1]+[r[n] for n in names] for r in rows],float))
    wv=np.ones(len(y))
    for it in range(50):
        c,*_=np.linalg.lstsq(A*wv[:,None],y*wv,rcond=None); res=y-A@c; wv=1/np.sqrt(np.maximum(np.abs(res),0.05))
    return np.mean(np.abs(res)<=math.log(2)), np.round(c,3)
for names in (["votes"],["nr","ns","votes"],["nr","ns","votes","near","dist","span","first"]):
    print("L1",names,l1(names))
# best within-x2 constant
cs=np.linspace(7,10,61); print("best constant", max((np.mean(np.abs(y-c)<=math.log(2)),round(math.exp(c),0)) for c in cs))
V=np.array([r["votes"] for r in rows],float); NR=np.array([r["nr"] for r in rows],float); NS=np.array([r["ns"] for r in rows],float)
best=(0,)
for a in np.linspace(6.5,9,51):
    for b in np.linspace(-0.2,0.6,17):
        for cc in np.linspace(-0.2,0.4,13):
            p=a+b*V+cc*np.maximum(NR,NS); s=np.mean(np.abs(y-p)<=math.log(2))
            if s>best[0]: best=(s,round(a,2),round(b,2),round(cc,2))
print("mode-seeking a + b votes + c max(nr,ns):",best)
