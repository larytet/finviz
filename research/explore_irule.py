import numpy as np, collections
from scipy.optimize import minimize
from hz_common import windows, X
from rules import order
from pairs_common import identified_pairs
C=collections.Counter(); n=0; data=[]
for w in windows():
    for d in identified_pairs(w):
        s,top,j,ti=d["body"],d["top"],d["j"],d["i"]; sg=1 if top else -1
        o=[order(s,k,top) for k in range(200)]
        I=[k for k in range(j-4) if min(o[k])>=10]
        if ti not in I: C["true i not order>=10"]+=1; continue
        n+=1; F={}
        for i in I:
            a=(s[j]-s[i])/(X[j]-X[i]); ly=s[i]+a*(X-X[i]); g=sg*(s-ly)
            cb=int((g[i+1:j]<-3).sum()); ca=int((g[j+1:]<-3).sum()); cb0=int((g[i+1:j]<-0.5).sum())
            idx=np.flatnonzero(np.abs(g[i:])<=8)+i; t=1+int((np.diff(idx)>8).sum()) if len(idx) else 0
            near=int((np.abs(g[i:])<=3).sum())
            F[i]=dict(cb=cb,cb0=cb0,ca=ca,t=t,near=near,o=min(o[i]),ol=o[i][0],orr=o[i][1],L=j-i,ext=-sg*s[i],slope=abs(a))
        rules={
         "earliest with cb<=0": lambda: min([i for i in I if F[i]["cb"]==0] or [None],key=lambda v:v if v is not None else 999),
         "earliest with cb<=2": lambda: min([i for i in I if F[i]["cb"]<=2] or [None],key=lambda v:v if v is not None else 999),
         "earliest with cb<=6": lambda: min([i for i in I if F[i]["cb"]<=6] or [None],key=lambda v:v if v is not None else 999),
         "max touches, then earliest": lambda: max(I,key=lambda i:(F[i]["t"],-i)),
         "max touches, then latest": lambda: max(I,key=lambda i:(F[i]["t"],i)),
         "max order": lambda: max(I,key=lambda i:F[i]["o"]),
         "most extreme price": lambda: max(I,key=lambda i:F[i]["ext"]),
         "backward tangent (min crossings 0.5px), earliest": lambda: max(I,key=lambda i:(-F[i]["cb0"],-i)),
         "max near(3px) votes": lambda: max(I,key=lambda i:(F[i]["near"],-i)),
         "nearest anchor (latest)": lambda: max(I),
         "earliest anchor": lambda: min(I),
        }
        for nm,f in rules.items(): C[nm]+= f()==ti
        keys=["cb","ca","t","o","ol","orr","L","slope","near"]
        Xg=np.array([[np.log1p(F[i]["cb"]),np.log1p(F[i]["ca"]),F[i]["t"],np.log1p(F[i]["o"]),np.log1p(F[i]["ol"]),np.log1p(F[i]["orr"]),F[i]["L"]/100,F[i]["slope"],np.log1p(F[i]["near"])] for i in I])
        data.append((Xg,np.array([i==ti for i in I])))
print("pairs with true i order>=10:",n, dict((k,v) for k,v in C.items() if k.startswith("true")))
for k,v in sorted(C.items(),key=lambda t:-t[1]):
    if not k.startswith("true"): print(f"  {k:48s} {v/n:.3f}")
def nll(b,D):
    t=0
    for Xg,y in D: z=Xg@b; mx=z.max(); t-=np.log(np.exp(z[y]-mx).sum())-np.log(np.exp(z-mx).sum())
    return t+0.01*b@b
rng=np.random.default_rng(0); idx=rng.permutation(len(data)); hits=0
for f in np.array_split(idx,5):
    fs=set(f); tr=[data[k] for k in idx if k not in fs]; b=minimize(nll,np.zeros(9),args=(tr,),method="L-BFGS-B").x
    for k in f: Xg,y=data[k]; hits+=y[np.argmax(Xg@b)]
print("logit CV i|j:",hits/len(data))
b=minimize(nll,np.zeros(9),args=(data,),method="L-BFGS-B").x; print(dict(zip(keys,b.round(2))))
