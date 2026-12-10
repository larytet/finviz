import numpy as np, pickle, os
exec(open("explore_refitW.py").read().split("tr=build")[0])
cache="/tmp/pairs_all.pkl"
if os.path.exists(cache): D=pickle.load(open(cache,"rb"))
else: D=build(["1","2","3","4"]); pickle.dump(D,open(cache,"wb"))
D=[d for d in D]
def nll(b):
    s=0
    for d in D:
        if d is None or not d[1].any(): continue
        z=d[0]@b; m=z.max(); s-=np.log(np.exp(z[d[1]]-m).sum())-np.log(np.exp(z-m).sum())
    return s+0.01*b@b
def acc(W): return np.mean([d is not None and d[1][np.argmax(d[0]@np.array(W))] for d in D])
b=minimize(nll,np.array(W101_SET1,float),method="L-BFGS-B").x
print("window-kinds",len(D),"cand-has-true",np.mean([d is not None and d[1].any() for d in D]))
for nm,W in (("W101",W101),("W101_SET1",W101_SET1),("logit all",b)): print(f"{nm:10s} top-1 {acc(W):.4f}", np.round(W,3).tolist())
# coordinate search on top-1
W=np.array(b); best=acc(W); rng=np.random.default_rng(0)
for it in range(6):
    for k in range(9):
        for step in (0.5,0.2,0.1,0.05):
            for sg in (1,-1):
                W2=W.copy(); W2[k]+=sg*step*max(abs(W[k]),0.3); a=acc(W2)
                if a>best: best,W=a,W2
    print("iter",it,"top-1 %.4f"%best, np.round(W,3).tolist(), flush=True)
