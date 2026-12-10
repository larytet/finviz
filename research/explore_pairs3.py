import pickle, numpy as np, collections
from scipy.optimize import minimize
import os; rows=pickle.load(open("/tmp/pairrows_"+os.environ.get("FV_SETS","1,2,3")+".pkl","rb"))
G=collections.defaultdict(list)
for _,g,y,f in rows: G[g].append((y,f))
keys=["ls","nb","cb","ca","touch","L","oi","oil","oj","ojr","jr","slope","dist"]
def fx(f): 
    v=[f["ls"],f["nb"],np.log1p(f["cb"]),np.log1p(f["ca"]),f["touch"],f["L"]/600,np.log1p(f["oi"]),np.log1p(f["oil"]),np.log1p(f["oj"]),np.log1p(f["ojr"]),f["jr"]/60,f["slope"],f["dist"]/200]
    return v
data=[(np.array([fx(f) for _,f in L]),np.array([y for y,_ in L])) for L in G.values()]
def nll(b,D):
    t=0
    for Xg,y in D: z=Xg@b; m=z.max(); t-= (np.log(np.exp(z[y==1]-m).sum())-np.log(np.exp(z-m).sum()))
    return t+0.01*b@b
rng=np.random.default_rng(0); idx=rng.permutation(len(data)); folds=np.array_split(idx,5); hits=0
for f in folds:
    tr=[data[k] for k in idx if k not in set(f)]; b=minimize(nll,np.zeros(len(keys)),args=(tr,),method="L-BFGS-B").x
    for k in f:
        Xg,y=data[k]; hits+= y[np.argmax(Xg@b)]==1
print(f"conditional logit CV top1: {hits}/{len(data)} = {hits/len(data):.3f}")
b=minimize(nll,np.zeros(len(keys)),args=(data,),method="L-BFGS-B").x
for k,v in zip(keys,b): print(f"  {k:6s} {v:+.3f}")
