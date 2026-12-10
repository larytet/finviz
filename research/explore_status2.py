import numpy as np
exec(open("explore_status.py").read().split('print("n"')[0])
def best_acc(v,s):
    # ordinal: choose thresholds t1<t2<t3<t4 so that class = number of thresholds exceeded -2; optimize each boundary separately
    v=np.asarray(v); s=np.asarray(s); ok=0; ths=[]
    for lo in (-2,-1,0,1):
        m=(s==lo)|(s==lo+1); vv=v[m]; ss=s[m]
        cand=np.unique(vv); best=(0,None)
        for t in cand:
            a=((vv>t)==(ss==lo+1)).sum()
            if a>best[0]: best=(a,t)
        ths.append(best[1])
    pred=np.full(len(v),-2)
    for t in ths: pred+= (v>t)
    return np.mean(pred==s), ths
S=[r[0] for r in rows]
def lineprice(r):
    w=r[7]; M,m=w["patternsMaxRange"],w["patternsMinRange"]; return M-(r[6]["y2"]+0.5)*(M-m)/300
defs={
 "px close": [r[1] for r in rows],
 "px close+0.5": [r[1]+0.5*(1 if r[6]["kind"]==2 else -1) for r in rows],
 "px open": [r[2] for r in rows],
 "px mid body": [(r[1]+r[2])/2 for r in rows],
 "px prev close": [r[5] for r in rows],
 "pct of line price": [ (1 if r[6]["kind"]==2 else -1)*0 + (-(r[1])*(r[7]["patternsMaxRange"]-r[7]["patternsMinRange"])/300)/lineprice(r)*-1 for r in rows],
 "px / atr": [r[1]/max(np.abs(np.diff(pxw(r[7]["close"],r[7]))).mean(),1e-6) for r in rows],
}
for k,v in defs.items():
    a,t=best_acc(v,S); print(f"{k:20s} {a:.4f}", np.round(np.array(t,float),4).tolist())
