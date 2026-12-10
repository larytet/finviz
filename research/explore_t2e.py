exec(open("explore_t2d.py").read().split("import collections")[0])
import collections, numpy as np
# group id = ticker + snapshot pair (use pa strength set signature)
gid=[]; key={}
for r in rows:
    k=(r[3], round(r[6]["gc"]-r[6]["absgc"]*0,3) if False else None)
ids=collections.defaultdict(list)
# a ticker-pair is identified by (ticker, fa close, fb close): use gc of line 0 of same ticker - simpler: consecutive rows from same combination share fa['lv'],fb['lv']
for n,r in enumerate(rows): ids[(r[3],round(r[6]["lv"],6),round(r[7]["lv"],6),round(r[6]["rng"],3),round(r[7]["rng"],3))].append(n)
y=np.array([r[0] for r in rows]); G=np.zeros(len(rows),int)
for g,(k,v) in enumerate(ids.items()): G[v]=g
def feat(r,name):
    fa,fb=r[6],r[7]
    if name=="d|gc|": return abs(fb["gc"])-abs(fa["gc"])
    if name=="dgc": return fb["gc"]-fa["gc"]
    if name=="dlog|gc|": return np.log1p(abs(fb["gc"]))-np.log1p(abs(fa["gc"]))
    if name=="d|gc| per L": return (abs(fb["gc"])-abs(fa["gc"]))/(600-r[4]["x1"])
    if name=="dgh": return fb["gh"]-fa["gh"]
    if name=="dgl": return fb["gl"]-fa["gl"]
def fe_r2(names,fe=True):
    Z=np.array([[feat(r,n) for n in names] for r in rows])
    if fe:
        D=np.zeros((len(rows),G.max()+1)); D[np.arange(len(rows)),G]=1; Z=np.c_[Z,D]
    else: Z=np.c_[Z,np.ones(len(rows))]
    b=np.linalg.lstsq(Z,y,rcond=None)[0]; return 1-np.var(y-Z@b)/np.var(y), b[:len(names)]
print("n",len(y),"groups",G.max()+1)
print("FE only", round(fe_r2([])[0],3))
for nm in ["d|gc|","dgc","dlog|gc|","d|gc| per L","dgh","dgl"]:
    r2,b=fe_r2([nm]); r2n,bn=fe_r2([nm],fe=False); print(f"  {nm:12s} FE+feat R2 {r2:.3f} coef {b[0]:+.4f} | no-FE R2 {r2n:.3f}")
