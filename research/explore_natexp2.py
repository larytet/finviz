import json, glob, os, numpy as np, sys
sys.path.insert(0, os.path.expanduser("~/fvr/finviz-research"))
import finviz_patterns as fp
B=os.path.expanduser("~/fvr/finviz_samples"); N=B+"/new_2026-12-10"
X=np.arange(200)*600/199
tick=sorted({os.path.basename(p).split("_")[1] for p in glob.glob(N+"/daily_*_b*.json")})
def J(p): d=json.load(open(p)); return None if "_error" in d else d
def frame(d):
    o,h,l,c=(np.array(d[k][-200:],float) for k in ("open","high","low","close")); lo,hi=fp.nice_range(h.max(),l.min())
    f=lambda v:(hi-v)*300/(hi-lo); return dict(o=f(o),h=f(h),l=f(l),c=f(c),lo=lo,hi=hi)
rows=[]
for t in tick:
    e=J(f"{B}/daily_{t}.json"); l=J(f"{N}/daily_{t}_b1000.json")
    if not (e and l) or l["date"][-1]!=e["date"][-1]: continue
    Fe,Fl=frame(e),frame(l)
    for pe in e["patterns"]:
        for pl in l["patterns"]:
            if pe["kind"]==pl["kind"] and pe["x1"]==pl["x1"] and pe["y1"]==pl["y1"] and pe["y2"]==pl["y2"] and pe["kind"]<=3:
                def gap(F,p):
                    ly=p["y1"]+(p["y2"]-p["y1"])*(600-p["x1"])/(p["x2"]-p["x1"])
                    if p["kind"]==1: return abs(F["c"][-1]-ly)
                    return (F["c"][-1]-ly) if p["kind"]==2 else (ly-F["c"][-1])
                rows.append((t,pe["kind"],pe["bounces"],pl["bounces"],pe["strength"],pl["strength"],gap(Fe,pe),gap(Fl,pl),pe["status"],pl["status"], 600-pe["x1"]))
print(f"{'tk':5s} k  b_e b_l   S_early     S_late   ratio   gap_e   gap_l  st_e st_l   L")
for r in rows: print(f"{r[0]:5s} {r[1]}  {r[2]}   {r[3]}  {r[4]:9.1f}  {r[5]:9.1f}  {r[5]/r[4]:6.3f}  {r[6]:6.1f}  {r[7]:6.1f}   {r[8]:+d}   {r[9]:+d}  {r[10]}")
a=np.array([[np.log(r[5]/r[4]), r[7]-r[6], r[3]-r[2], np.log(max(r[7],0.5)/max(r[6],0.5))] for r in rows])
m=a[:,2]==0
print("n same-bounce", m.sum(), "corr log ratio vs d gap", np.corrcoef(a[m,0],a[m,1])[0,1].round(3), " vs log gap ratio", np.corrcoef(a[m,0],a[m,3])[0,1].round(3))
