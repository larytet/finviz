import numpy as np, collections
from scipy.optimize import minimize
from hz_common import windows, X, pxw
from rules import nice_unit, order
data=[]
for w in windows():
    K1=[p for p in w["patterns"] if p["kind"]==1]
    if not K1: continue
    M,m=w["patternsMaxRange"],w["patternsMinRange"]; pp=(M-m)/300; U=nice_unit(max(w["high"]),min(w["low"])); h=U/2
    O,C,H,L=(pxw(w[k],w) for k in ("open","close","high","low")); top=np.minimum(O,C); bot=np.maximum(O,C)
    ot=[order(top,k,True) for k in range(200)]; ob=[order(bot,k,False) for k in range(200)]
    ks=np.arange(np.ceil(m/h),np.floor(M/h)+1); levels=[(M-k*h)/pp for k in ks]
    tgt=K1[0]["y1"]
    rows=[]; ys=[]
    band=h/2/pp  # +-U/4 in px
    for y,kk in zip(levels,ks):
        if y<0 or y>300: continue
        f=[]
        for K in (3,5,10,15,25,40):
            sw=sum(1 for k in range(200) if (min(ot[k])>=K and abs(top[k]-y)<=band) or (min(ob[k])>=K and abs(bot[k]-y)<=band))
            f.append(np.log1p(sw))
        cross=np.sum((top<=y)&(bot>=y)); f.append(np.log1p(cross))
        f.append(np.log1p(np.sum((np.abs(H-y)<=band)|(np.abs(L-y)<=band))))
        f.append(np.log1p(np.sum(np.abs(C-y)<=band)))
        f.append(abs(C[-1]-y)/100); f.append(float(abs(kk%2)<1e-9)); f.append(abs(y-150)/100)
        f.append(np.log1p(np.sum((np.abs(C-y)<=band)[150:])))
        rows.append(f); ys.append(int(np.floor(y))==tgt or abs(y-tgt)<=1.0)
    if sum(ys)>=1: data.append((np.array(rows),np.array(ys)))
names=["sw3","sw5","sw10","sw15","sw25","sw40","crossbars","hl touch","close in band","|close-y|/100","full grid","|y-150|/100","close in band last50"]
print("windows",len(data))
def nll(b,D):
    t=0
    for Xg,y in D: z=Xg@b; mx=z.max(); t-=np.log(np.exp(z[y]-mx).sum())-np.log(np.exp(z-mx).sum())
    return t+0.01*b@b
rng=np.random.default_rng(0); idx=rng.permutation(len(data)); hits=0
for f in np.array_split(idx,5):
    fs=set(f); tr=[data[k] for k in idx if k not in fs]; b=minimize(nll,np.zeros(len(names)),args=(tr,),method="L-BFGS-B").x
    for k in f: Xg,y=data[k]; hits+=y[np.argmax(Xg@b)]
print("CV top1",hits/len(data))
b=minimize(nll,np.zeros(len(names)),args=(data,),method="L-BFGS-B").x
for n_,v in zip(names,b): print(f"  {n_:22s} {v:+.3f}")
