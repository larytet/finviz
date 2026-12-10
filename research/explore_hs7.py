import numpy as np, collections
from hz_common import windows, X, pxw
from rules import original_lines, gaps_for, line_from, order
rows=[]
for w in windows():
    O=original_lines(w); Po,Pc=pxw(w["open"],w),pxw(w["close"],w)
    hs={(q["x2"],q["kind"]) for q in w["patterns"] if q["kind"] in (16,17)}
    for p in w["patterns"]:
        if p["kind"] not in (2,3): continue
        sg=1 if p["kind"]==2 else -1; top=p["kind"]==2
        body=np.minimum(Po,Pc) if top else np.maximum(Po,Pc); v=-sg*body  # larger = more extreme
        i=int(np.flatnonzero(np.floor(X)==p["x1"])[0]); reps=gaps_for(sg*(body-line_from(O[id(p)])),i)
        rep=(p["x1"],16 if top else 17) in hs
        if len(reps)<2: continue
        r=reps[1]; oi=order(body,i,top)
        # left shoulder: most extreme body before head that is a swing with right order>=10 and below head
        Ls=[k for k in range(0,i-5) if min(order(body,k,top)[1],999)>=10 and v[k]<v[i]]
        l=max(Ls,key=lambda k:v[k]) if Ls else None
        f=dict(rep=rep,kind=p["kind"],head_ext=oi[0]>=i and oi[1]>=199-i,head_left=oi[0],i=i,r=r,rpos=199-r,
               dr=v[i]-v[r], dl=(v[i]-v[l]) if l is not None else np.nan, sym=abs(v[l]-v[r]) if l is not None else np.nan,
               lgap=(i-l) if l is not None else np.nan, rgap=r-i, bounces=p["bounces"], trough_r=v[i]-v[i:r+1].min(), status=p["status"])
        rows.append(f)
P=[r for r in rows if r["rep"]]; N=[r for r in rows if not r["rep"]]
print("lines",len(rows),"with H&S",len(P))
for k in ("head_ext","head_left","i","rpos","dr","dl","sym","lgap","rgap","bounces","trough_r","status"):
    a=np.array([r[k] for r in P],float); b=np.array([r[k] for r in N],float); b=b[~np.isnan(b)]; a=a[~np.isnan(a)]
    print(f"  {k:10s} H&S {np.round(np.percentile(a,[0,50,100]),1)}  others p5/50/95 {np.round(np.percentile(b,[5,50,95]),1)}")
