import numpy as np, collections
exec(open("explore_status.py").read().split('print("n"')[0])
byw=collections.defaultdict(list)
for r in rows: byw[id(r[7])].append(r)
W={id(r[7]):r[7] for r in rows}
tot=0; err_w=0; fixed=0; deltas=[]; amb=0
for k,rs in byw.items():
    if all(st(r[1])==r[0] for r in rs): continue
    err_w+=1
    # delta in px of price move (up = negative px). resistance d = c - y2 -> c+delta; support d = y2 - c -> -delta
    ok=[]
    for dl in np.arange(-30,30.01,0.25):
        if all(st(r[1]+ (dl if r[6]["kind"]==2 else -dl))==r[0] for r in rs): ok.append(dl)
    w=W[k]; c=pxw(w["close"],w)
    if ok:
        fixed+=1; d=min(ok,key=abs); deltas.append((d,len(rs),abs(np.diff(c)).mean()))
print("windows with a status error",err_w,"explained by one shift",fixed)
dd=np.array([d[0] for d in deltas]); print("needed |shift| px percentiles 10/50/90",np.round(np.percentile(np.abs(dd),[10,50,90]),2))
print("needed shift / mean daily move median %.2f"%np.median([abs(d[0])/d[2] for d in deltas]))
print("multi-line windows explained:",sum(1 for d in deltas if d[1]>1),"of",sum(1 for k,rs in byw.items() if len(rs)>1 and not all(st(r[1])==r[0] for r in rs)))
# sanity: random shifts of same size on correct windows, how often consistent? (how restrictive is the test)
