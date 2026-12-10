"""Linear (logistic) selection score over candidates; grouped CV; top-1 agreement with Finviz's strongest line and with any shown line."""
import numpy as np, pickle, os
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import GradientBoostingClassifier
from load import load_windows
from feats import X, px
from select_eval import candidates, same
W = [w for w in load_windows() if w["patterns"]]
cache="/tmp/cands.pkl"
if os.path.exists(cache): G=pickle.load(open(cache,"rb"))
else:
    G=[]
    for gi,w in enumerate(W):
        c=px(w["close"],w)
        for kind in (2,3):
            L=[p for p in w["patterns"] if p["kind"]==kind]
            if not L: continue
            best=max(L,key=lambda p:p["strength"]); C=candidates(w,kind,2,5)
            rows=[]
            for cand in C:
                i,x1,y1,y2,reps,f=cand
                gap=(c[-1]-y2) if kind==2 else (y2-c[-1]); a=(y2-y1)/(600-X[i])
                rows.append(dict(n=f[0], slogd=f[1], segp=f[2], lL=f[3], slope=f[4], last=X[reps[-1]]/600, gap=gap/100, gap_abs=abs(gap)/100,
                                 neg=float(gap<-10), up=float(-a*(1 if kind==2 else -1)>0), shown=any(same(cand,p) for p in L), best=same(cand,best)))
            G.append((gi,kind,rows))
    pickle.dump(G,open(cache,"wb"))
names=["n","slogd","segp","lL","slope","last","gap","gap_abs","neg"]
def mat(rows): return np.array([[r[k] for k in names] for r in rows],float)
groups=np.array([g[0] for g in G]); folds=groups%5
for label,Model in (("logistic",lambda: LogisticRegression(C=1.0,max_iter=2000)),("GBM (ceiling)",lambda: GradientBoostingClassifier(n_estimators=200,max_depth=3,random_state=0))):
  for target in ("best","shown"):
    top1=top1_any=tot=0; coefs=[]
    for f in range(5):
        tr=[g for g,fo in zip(G,folds) if fo!=f and g[2]]; te=[g for g,fo in zip(G,folds) if fo==f]
        Xtr=np.vstack([mat(g[2]) for g in tr]); ytr=np.concatenate([[r[target] for r in g[2]] for g in tr])
        m=Model().fit(Xtr,ytr)
        if hasattr(m,"coef_"): coefs.append(m.coef_[0])
        for g in te:
            tot+=1
            if not g[2]: continue
            s=m.decision_function(mat(g[2])) if hasattr(m,"decision_function") else m.predict_proba(mat(g[2]))[:,1]
            k=int(np.argmax(s)); top1+=g[2][k]["best"]; top1_any+=g[2][k]["shown"]
    print(f"{label:14s} trained on '{target}': top-1 = Finviz strongest {top1}/{tot}={top1/tot:.3f}; top-1 is a shown line {top1_any}/{tot}={top1_any/tot:.3f}")
    if coefs: print("   mean coef:", dict(zip(names,np.round(np.mean(coefs,0),3))))
