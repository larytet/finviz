import numpy as np, math
from hz_common import windows, X, pxw
CP=np.array([10.709,-2.519,0.609,0.342,-0.650,-1.333])
def clusters(d,tol,gap=8):
    hit=np.flatnonzero(d<=tol); cl=[]; last=-99
    for b in hit:
        if b-last>gap: cl.append([b])
        else: cl[-1].append(b)
        last=b
    return [min(c,key=lambda b:d[b]) for c in cl]
out={}
for w in windows():
    k1=[p for p in w["patterns"] if p["kind"]==1]
    if not k1: continue
    y=k1[0]["y1"]+0.5; O,C=pxw(w["open"],w),pxw(w["close"],w); top=np.minimum(O,C); bot=np.maximum(O,C)
    for mode in ("both edges","inside or edge","resistance side","support side","nearer side by close"):
        if mode=="both edges": d=np.minimum(np.abs(top-y),np.abs(bot-y)); g=d
        elif mode=="inside or edge": d=np.where((top<=y)&(bot>=y),0,np.minimum(np.abs(top-y),np.abs(bot-y))); g=d
        elif mode=="resistance side": d=np.abs(top-y); g=top-y
        elif mode=="support side": d=np.abs(bot-y); g=y-bot
        else:
            res=C[-1]>y; d=np.abs((top if res else bot)-y); g=(top-y) if res else (y-bot)
        for tol in (4,8):
            reps=clusters(d,tol)
            if len(reps)<2: pred=np.nan
            else:
                e=[max(np.abs(g[a:c+1]).max(),0) for a,c in zip(reps[:-1],reps[1:])]
                pred=CP@np.r_[1,len(reps),np.log(np.diff(X[np.array(reps)])).sum(),np.log1p(e).sum(),np.log(600),0]
            out.setdefault((mode,tol),[]).append((pred,math.log(k1[0]["strength"])))
for k,v in out.items():
    a=np.array(v); ok=~np.isnan(a[:,0])
    print(f"  {k[0]:22s} tol {k[1]}: n {ok.sum()} corr {np.corrcoef(a[ok,0],a[ok,1])[0,1]:+.3f}")
