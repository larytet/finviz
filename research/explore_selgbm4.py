import numpy as np, pickle
from sklearn.ensemble import HistGradientBoostingClassifier
D=pickle.load(open("/tmp/selcomp_j100.pkl","rb")); N=2511
D=[(F[F[:,7]*60<80],y[F[:,7]*60<80]) for F,y in (d for d in D if d is not None)]; D=[d for d in D if len(d[1])]
W=np.array([-2.773,-0.763,0.415,1.168,0.445,0.741,1.563,-3.899,3.166,0.949])
def feats(F):
    sc=F[:,:10]@W; rank=np.argsort(np.argsort(-sc)); return np.c_[F[:,:21], sc-sc.max(), rank, F[:,9]-F[:,9].max()]
rng=np.random.default_rng(0); folds=rng.integers(0,5,len(D)); hits=0; lin=0
for k in range(5):
    tr=[d for d,f in zip(D,folds) if f!=k]; te=[d for d,f in zip(D,folds) if f==k]
    m=HistGradientBoostingClassifier(max_iter=300,learning_rate=0.05,max_leaf_nodes=31).fit(np.vstack([feats(d[0]) for d in tr]),np.concatenate([d[1] for d in tr]))
    for d in te:
        hits+=d[1][np.argmax(m.predict_proba(feats(d[0]))[:,1])]; lin+=d[1][np.argmax(d[0][:,:10]@W)]
print("GBM CV top-1 %.4f linear %.4f coverage %.4f"%(hits/N,lin/N,sum(d[1].any() for d in D)/N))
