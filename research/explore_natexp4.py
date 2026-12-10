import json, glob, os, numpy as np, sys
sys.path.insert(0, os.path.expanduser("~/fvr/finviz-research"))
import finviz_patterns as fp
B=os.path.expanduser("~/fvr/finviz_samples"); N=B+"/new_2026-12-10"
tick=sorted({os.path.basename(p).split("_")[1] for p in glob.glob(N+"/daily_*_b*.json")})
def J(p): d=json.load(open(p)); return None if "_error" in d else d
X=np.arange(200)*600/199
def F(d,p):
    o,h,l,c,v=(np.array(d[k][-200:],float) for k in ("open","high","low","close","volume")); lo,hi=fp.nice_range(h.max(),l.min()); f=lambda a:(hi-a)*300/(hi-lo)
    O,H,L,C=f(o),f(h),f(l),f(c); ly=p["y1"]+(p["y2"]-p["y1"])*(X-p["x1"])/(p["x2"]-p["x1"]); sg=1 if p["kind"]==2 else -1
    if p["kind"]==1: sg=1 if C[-1]>ly[-1] else -1
    g=lambda a: sg*(a[-1]-ly[-1])
    return dict(gc=g(C),go=g(O),gh=g(H),gl=g(L),gmin=min(g(H),g(L)),gbody=min(g(O),g(C)),rng=abs(H[-1]-L[-1]),body=abs(O[-1]-C[-1]),lv=np.log(v[-1]+1),
                lvrel=np.log(v[-1]/v[:-1].mean()), lcgap=np.log(abs(g(C))+1), std=np.std(C), ret=C[-1]-C[-2])
rows=[]
for t in tick:
    e=J(f"{B}/daily_{t}.json"); l=J(f"{N}/daily_{t}_b1000.json")
    if not (e and l) or l["date"][-1]!=e["date"][-1]: continue
    for pe in e["patterns"]:
        for pl in l["patterns"]:
            if pe["kind"]==pl["kind"]<=3 and (pe["x1"],pe["y1"],pe["y2"],pe["bounces"])==(pl["x1"],pl["y1"],pl["y2"],pl["bounces"]):
                fe,fl=F(e,pe),F(l,pl); rows.append((np.log(pl["strength"]/pe["strength"]), {k:fl[k]-fe[k] for k in fe}, pe["kind"]))
y=np.array([r[0] for r in rows]); print("n", len(y), "std of log ratio", y.std().round(3))
for k in rows[0][1]:
    x=np.array([r[1][k] for r in rows]); print(f"  corr dlog S vs d{k:6s} {np.corrcoef(x,y)[0,1]:+.3f}")
for kind in (1,2,3):
    m=np.array([r[2]==kind for r in rows]); x=np.array([r[1]["gc"] for r in rows]); print("kind",kind,"n",m.sum(),"corr vs dgc", np.corrcoef(x[m],y[m])[0,1].round(3))
