import os, sys, math, numpy as np, collections
sys.path.insert(0, os.path.expanduser("~/fvr/fvtop"))
import finviz_patterns as fp
from hz_common import windows
from rules import nice_unit
W=[]
for w in windows():
    k1=[q for q in w["patterns"] if q["kind"]==1]
    if not k1: continue
    o=np.array(w["open"][-200:],float); c=np.array(w["close"][-200:],float)
    M,m=w["patternsMaxRange"],w["patternsMinRange"]; U=nice_unit(max(w["high"][-200:]),min(w["low"][-200:])); pp=300/(M-m)
    tops,bots=np.maximum(o,c),np.minimum(o,c); sw=[]
    for k in range(200):
        for val,top in ((tops[k],True),(bots[k],False)):
            s=-tops if top else bots
            if min(fp.extremity(s,k,True))>=fp.KIND1_SWING_ORDER: sw.append((k,val))
    W.append((k1[0]["y1"],sw,M,U,pp,c[-1]))
def run(T,G,pick):
    hits=0
    for y,sw,M,U,pp,last in W:
        votes=collections.defaultdict(list)
        raws=[]
        for k,val in sw:
            lev=round(val/(U/2)); d=abs(val-lev*U/2)*pp
            if d<=T: votes[("g",lev)].append(val)
            else: raws.append((k,val))
        # group raw swings within G px
        raws.sort(key=lambda kv:kv[1])
        groups=[]
        for k,val in raws:
            if groups and abs(val-groups[-1][-1][1])*pp<=G: groups[-1].append((k,val))
            else: groups.append([(k,val)])
        for gi,g in enumerate(groups): votes[("r",gi)]=[v for _,v in g]; votes[("r",gi,"k")]=None
        cand={}
        for key,vals in votes.items():
            if vals is None: continue
            if key[0]=="g": row=math.floor((M-key[1]*U/2)*pp+1e-9); price=key[1]*U/2
            else:
                g=groups[key[1]]
                v={"first":g[0][1] if True else None}
                gs=sorted(g); vv={"mean":np.mean([x for _,x in g]),"latest":max(g)[1],"earliest":min(g)[1]}[pick]
                row=math.floor((M-vv)*pp+1e-9); price=vv
            cand[key]=(len(vals),-abs(price-last),row)
        if not cand: continue
        best=max(cand.values()); hits+=best[2]==y
    return hits/len(W)
print("n",len(W))
print("current (T inf) %.4f"%run(1e9,0,"mean"))
for T in (7,8,8.5,9,9.5,10,11):
    for G in (0,2,4):
        for pick in ("mean","latest","earliest"):
            print(T,G,pick,"%.4f"%run(T,G,pick))
