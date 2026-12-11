import numpy as np, pickle
from sklearn.ensemble import HistGradientBoostingClassifier
D=[d for d in pickle.load(open("/tmp/sel216.pkl","rb")) if d is not None]
W=np.array([-1.883,-0.593,0.806,1.118,0.424,0.706,1.489,-4.32,3.166,0.405])
def feats(F):
    sc=F@W; rank=np.argsort(np.argsort(-sc)); return np.c_[F, sc-sc.max(), rank, F[:,9]-F[:,9].max()]
rng=np.random.default_rng(0); folds=rng.integers(0,5,len(D)); hits=0; lin=0
for k in range(5):
    tr=[d for d,f in zip(D,folds) if f!=k]; te=[d for d,f in zip(D,folds) if f==k]
    Xtr=np.vstack([feats(d[0]) for d in tr]); ytr=np.concatenate([d[1] for d in tr])
    m=HistGradientBoostingClassifier(max_iter=300,learning_rate=0.05,max_leaf_nodes=31).fit(Xtr,ytr)
    for d in te:
        p=m.predict_proba(feats(d[0]))[:,1]; hits+=d[1][np.argmax(p)]; lin+=d[1][np.argmax(d[0]@W)]
print("window-kinds",len(D),"GBM CV top-1 %.4f"%(hits/len(D)),"linear %.4f"%(lin/len(D)),"coverage %.4f"%np.mean([d[1].any() for d in D]))
