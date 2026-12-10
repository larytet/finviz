import numpy as np, collections
from load import load_windows
from feats import features, px
W = [w for w in load_windows() if w["patterns"]]
ys=[]; gid=[]; k1=[]; wf=[]
for gi,w in enumerate(W):
    s1=[p["strength"] for p in w["patterns"] if p["kind"]==1]
    for p in w["patterns"]:
        if p["kind"] in (2,3):
            ys.append(np.log(p["strength"])); gid.append(gi); k1.append(np.log(s1[0]) if s1 else np.nan)
ys=np.array(ys); gid=np.array(gid); k1=np.array(k1)
m=np.array([ys[gid==g].mean() for g in gid]); cnt=np.array([(gid==g).sum() for g in gid])
sel=cnt>=2
print("lines in multi-line windows", sel.sum(), " share of var explained by window mean (upper bound incl. own):", round(1-((ys-m)[sel]).var()/ys[sel].var(),3))
# leave-one-out window mean
loo=np.array([(ys[gid==g].sum()-y)/(c-1) if c>1 else np.nan for y,g,c in zip(ys,gid,cnt)])
print("corr(log s, mean log s of OTHER lines in same window):", round(np.corrcoef(ys[sel],loo[sel])[0,1],3))
ok=~np.isnan(k1); print("corr(log s, log kind1 strength same window):", round(np.corrcoef(ys[ok],k1[ok])[0,1],3))
# kind 1 strength analysis quick
print("kind1 strength quantiles:", np.percentile([p["strength"] for w in W for p in w["patterns"] if p["kind"]==1],[0,10,50,90,100]).round(1))
