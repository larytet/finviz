import os, sys, numpy as np, collections, itertools
sys.path.insert(0, os.path.expanduser("~/fvr/fvtop"))
import finviz_patterns as fp
touch_clusters=fp.touch_clusters
from hz_common import windows
from rules import X, pxw
R=[]
for w in windows():
    Po,Pc=pxw(w["open"],w),pxw(w["close"],w)
    for q in w["patterns"]:
        if not 12<=q["kind"]<=15: continue
        top=q["kind"] in (12,14); sg=1 if top else -1
        body=np.minimum(Po,Pc) if top else np.maximum(Po,Pc); g=sg*(body-(q["y1"]+0.5))
        i=int(np.flatnonzero(np.floor(X)==q["x1"])[0])
        reps=touch_clusters(g,i); piv=fp._bounce_bars(g,i,-1)
        dc=g[reps[0]:reps[-1]+1].max() if len(reps)>=2 else 0.0
        dp=g[piv[0]:piv[-1]+1].max() if len(piv)>=2 else 0.0
        line=[p for p in w["patterns"] if p["kind"] in (2,3) and (p["x1"],p["y1"])==(q["x1"],q["y1"])]
        M,m=w['patternsMaxRange'],w['patternsMinRange']; lvl=M-(q['y1']+0.5)*(M-m)/300; v=np.abs(np.diff(Pc)).mean()
        R.append((q["strength"],dc*(M-m)/300/lvl*100,dc/v,dp,q["bounces"],(piv[-1]-piv[0]) if len(piv)>=2 else 0,line[0]["strength"] if line else np.nan,(reps[-1]-reps[0]) if len(reps)>=2 else 0,600-q["x1"]))
R=np.array(R,float); print("n",len(R),collections.Counter(R[:,0]))
names=["depth % of price","depth / v","bounces","pivot span bars","line strength","cluster span","length px"]
for k,n in enumerate(names):
    for gr in (1,2,3):
        v=R[R[:,0]==gr,k+1]
        if len(v): print(f"{n:16s} grade {gr}: median {np.nanmedian(v):.1f}  p10 {np.nanpercentile(v,10):.1f} p90 {np.nanpercentile(v,90):.1f}")
print("current rule (depth clusters <=120 ->3 else 2): %.3f"%np.mean(np.where(R[:,1]<=120,3,2)==R[:,0]))
best=[]
for k in range(len(names)):
    for t1,t2 in itertools.combinations(np.unique(np.percentile(R[:,k+1][~np.isnan(R[:,k+1])],np.arange(2,100,2))),2):
        for sg in (1,-1):
            v=R[:,k+1]*sg; a,b=sorted((t1*sg,t2*sg))
            pred=np.where(v<=a,3,np.where(v<=b,2,1)); best.append((np.mean(pred==R[:,0]),names[k],sg,round(t1,1),round(t2,1)))
best.sort(reverse=True); print(best[:5])
