import numpy as np, pickle
from sklearn.ensemble import HistGradientBoostingClassifier
TS=(3,6,8,9,10,11,12,13,15,20); nT=len(TS)
D=[d for d in pickle.load(open("/tmp/sel218y.pkl","rb"))]
N=len(D); D=[d for d in D if d is not None]
cols=[10+TS.index(10),10+nT+TS.index(10)]+list(range(2,10))
W=np.array([-2.224,-0.581,0.395,1.062,0.445,0.741,1.563,-4.104,3.166,0.759])
def feats(F):
    G=F[:,cols]; sc=G@W; rank=np.argsort(np.argsort(-sc)); return np.c_[F, sc-sc.max(), rank, F[:,9]-F[:,9].max()]
rng=np.random.default_rng(0); folds=rng.integers(0,5,len(D)); hits=0; lin=0
for k in range(5):
    tr=[d for d,f in zip(D,folds) if f!=k]; te=[d for d,f in zip(D,folds) if f==k]
    Xtr=np.vstack([feats(d[0]) for d in tr]); ytr=np.concatenate([d[1] for d in tr])
    m=HistGradientBoostingClassifier(max_iter=300,learning_rate=0.05,max_leaf_nodes=31).fit(Xtr,ytr)
    for d in te:
        p=m.predict_proba(feats(d[0]))[:,1]; hits+=d[1][np.argmax(p)]; lin+=d[1][np.argmax(d[0][:,cols]@W)]
print("N",N,"GBM CV top-1 %.4f"%(hits/N),"linear %.4f"%(lin/N),"coverage %.4f"%(sum(d[1].any() for d in D)/N))
