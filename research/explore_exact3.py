import numpy as np, math
from hz_common import windows
from rules import X, gaps_for, original_lines, line_from
from pairs_common import identified_pairs_px
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import cross_val_score
R=[]
for w in windows():
    Ol=original_lines(w); M,m=w["patternsMaxRange"],w["patternsMinRange"]; pp=(M-m)/300
    c=np.array(w["close"],float); o=np.array(w["open"],float); hi=np.array(w["high"]); lo=np.array(w["low"]); v=np.array(w["volume"],float)
    atr=np.mean(hi[-14:]-lo[-14:]); vol=np.std(np.diff(np.log(c)))
    for d in identified_pairs_px(w):
        q=d["p"]
        if q["bounces"]!=2: continue
        sg=1 if d["top"] else -1; g=sg*(d["body"]-line_from(Ol[id(q)])); i,j=d["i"],d["j"]
        e=max(g[i:j+1].max(),0); ea=max(g[j:].max(),0); L=600-X[i]; sl=Ol[id(q)][2]
        price_i=M-d["body"][i]*pp
        px=dict(L=L,dij=X[j]-X[i],e=e,ea=ea,slope=sl,i=i,j=j,cl=sg*(d["body"][-1]-line_from(Ol[id(q)])[-1]) if False else sg*((M-c[-1])/pp-line_from(Ol[id(q)])[-1]))
        pct=dict(L=L,dij=X[j]-X[i],e=e*pp/price_i,ea=ea*pp/price_i,slope=sl*pp/price_i,i=i,j=j,cl=px["cl"]*pp/price_i)
        atru=dict(L=L,dij=X[j]-X[i],e=e*pp/atr,ea=ea*pp/atr,slope=sl*pp/atr,i=i,j=j,cl=px["cl"]*pp/atr)
        extra=dict(price=math.log(c[-1]),vol=vol,lv=math.log(v.mean()+1),span=(M-m)/c[-1],top=float(d["top"]))
        R.append((math.log(q["strength"]),px,pct,atru,extra))
y=np.array([r[0] for r in R]); print("2-bounce identified lines",len(y),"log S std %.3f"%y.std())
for nm,k in (("px",1),("pct",2),("atr",3)):
    Xm=np.array([list(r[k].values()) for r in R]); Xe=np.array([list(r[k].values())+list(r[4].values()) for r in R])
    g=HistGradientBoostingRegressor(max_iter=300,learning_rate=0.05,max_leaf_nodes=15)
    print(nm,"GBM CV R2 %.3f, + price/vol/volume/span %.3f"%(cross_val_score(g,Xm,y,cv=5,scoring="r2").mean(),cross_val_score(g,Xe,y,cv=5,scoring="r2").mean()))
