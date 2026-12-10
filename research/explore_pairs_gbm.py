import pickle, numpy as np, collections
from sklearn.ensemble import HistGradientBoostingClassifier
import os; rows=pickle.load(open("/tmp/pairrows_"+os.environ.get("FV_SETS","1,2,3")+".pkl","rb"))
G=collections.defaultdict(list)
for _,g,y,f in rows: G[g].append((y,f))
keys=sorted(rows[0][3].keys()); print(keys)
gids=np.array(sorted(G)); rng=np.random.default_rng(0); fold=dict(zip(gids,rng.integers(0,5,len(gids))))
Xa=np.array([[f[k] for k in keys] for _,g,y,f in rows],float); ya=np.array([y for _,g,y,f in rows]); ga=np.array([g for _,g,y,f in rows]); fa=np.array([fold[g] for g in ga])
hits=0
for k in range(5):
    tr=fa!=k; m=HistGradientBoostingClassifier(max_iter=300,learning_rate=0.05,max_leaf_nodes=15).fit(Xa[tr],ya[tr]); p=m.predict_proba(Xa[~tr])[:,1]
    te_g=ga[~tr]; te_y=ya[~tr]
    for g in np.unique(te_g):
        idx=np.flatnonzero(te_g==g); hits+=te_y[idx[np.argmax(p[idx])]]
print(f"GBM grouped CV top-1: {hits}/{len(gids)} = {hits/len(gids):.3f}  (logit 0.537, rule 0.387)")
