"""Kind 1 selection among unit/2 grid candidates: pairwise logistic ranking on interpretable features, grouped CV; report top-1 and weights."""
import collections, numpy as np, math
from sklearn.linear_model import LogisticRegression
from hz_common import windows, pxw
def nice_unit(high, low):
    step=(high-low)/10; base=10.0**math.floor(math.log10(step)); m=math.ceil(step/base)
    m=10 if m>5 else 5 if m>2 else 2 if m>1 else m; return m*base
def swings(v,k,top):
    return np.array([v[i]==(v[max(0,i-k):i+k+1].min() if top else v[max(0,i-k):i+k+1].max()) for i in range(len(v))])
G=[]
for w in windows():
    k1=[p for p in w["patterns"] if p["kind"]==1]
    if not k1: continue
    M,m=w["patternsMaxRange"],w["patternsMinRange"]; U=nice_unit(max(w["high"]),min(w["low"])); pp=(M-m)/300
    levels=np.arange(math.ceil(m/(U/2)-1e-9), math.floor(M/(U/2)+1e-9)+1)*(U/2); ly=np.floor((M-levels)/pp+1e-9)
    if k1[0]["y1"] not in ly: continue
    t=int(np.flatnonzero(ly==k1[0]["y1"])[0])
    P={k:pxw(w[k],w) for k in ("open","high","low","close")}; bt=np.minimum(P["open"],P["close"]); bb=np.maximum(P["open"],P["close"])
    st=swings(bt,3,True); sb=swings(bb,3,False); hs=swings(P["high"],3,True); ls=swings(P["low"],3,False)
    age=199-np.arange(200)
    F=[]
    for y in (M-levels)/pp:
        near_top=st&(np.abs(bt-y)<=5); near_bot=sb&(np.abs(bb-y)<=5)
        nt,nb=near_top.sum(),near_bot.sum()
        cross=np.sum(np.diff(np.sign(P["close"]-y))!=0)
        F.append([nt+nb, float(nt>0 and nb>0), min(nt,nb), np.log1p(nt+nb), np.sum((near_top|near_bot)*np.exp(-age/60)),
                  abs(P["close"][-1]-y)/100, cross/10, float(abs(np.round(levels[0]/U)*U - levels[0])<1e-9),
                  np.sum((hs&(np.abs(P['high']-y)<=5))|(ls&(np.abs(P['low']-y)<=5))), (y<P["close"][-1])*1.0])
    G.append((np.array(F,float), t, len(G)))
names=["body swings","role reversal","min(top,bottom)","log1p swings","recency-weighted swings","dist to close/100","close crossings/10","on full gridline","high/low swings","level above price"]
print("windows", len(G))
folds=np.array([g[2]%5 for g in G]); top=0
coefs=[]
for f in range(5):
    Xd=[];yd=[]
    for F,t,gi in G:
        if gi%5==f: continue
        for j in range(len(F)):
            if j!=t: Xd.append(F[t]-F[j]); yd.append(1); Xd.append(F[j]-F[t]); yd.append(0)
    m=LogisticRegression(C=1.0,max_iter=3000,fit_intercept=False).fit(np.array(Xd),np.array(yd)); coefs.append(m.coef_[0])
    for F,t,gi in G:
        if gi%5==f: top+= int(np.argmax(F@m.coef_[0]))==t
print(f"pairwise linear ranking, grouped 5-fold: top-1 {top}/{len(G)} = {top/len(G):.3f}")
for nm,c in zip(names,np.mean(coefs,0)): print(f"   weight {nm:26s} {c:+.3f}")
