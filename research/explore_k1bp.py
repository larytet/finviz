import os, sys, math, numpy as np, collections
sys.path.insert(0, os.path.expanduser("~/fvr/fvtop"))
import finviz_patterns as fp
from hz_common import windows
from rules import nice_unit, pxw
W=[]
for w in windows():
    k1=[q for q in w["patterns"] if q["kind"]==1]
    if not k1: continue
    o=np.array(w["open"][-200:],float); c=np.array(w["close"][-200:],float)
    M,m=w["patternsMaxRange"],w["patternsMinRange"]; U=nice_unit(max(w["high"][-200:]),min(w["low"][-200:])); pp=300/(M-m)
    tops,bots=np.maximum(o,c),np.minimum(o,c); votes=collections.Counter()
    for k in range(200):
        for val,top in ((tops[k],True),(bots[k],False)):
            s=-tops if top else bots
            if min(fp.extremity(s,k,True))>=fp.KIND1_SWING_ORDER: votes[round(val/(U/2))]+=1
    Pt,Pb=(M-tops)*pp,(M-bots)*pp
    cands=range(int(math.ceil(m/(U/2))),int(math.floor(M/(U/2)))+1)
    rows=[]
    for L in cands:
        y=(M-L*U/2)*pp
        gr=Pb-y   # resistance from below: body bottom... use body top for resistance: price below the level -> top px > y
        gR=(Pt - y)          # >0 when body top is below the level (intact resistance)
        gS=(y - Pb)          # >0 when body bottom is above the level (intact support)
        nr=len(fp._bounce_bars(gR,0,-1)) if (np.abs(gR)<=7).any() else 0
        ns=len(fp._bounce_bars(gS,0,-1)) if (np.abs(gS)<=7).any() else 0
        both=np.minimum(np.abs(gR),np.abs(gS))
        rows.append((L,votes.get(L,0),nr,ns,math.floor(y+1e-9),-abs(L*U/2-c[-1])))
    W.append((k1[0]["y1"],rows))
def acc(fn):
    return np.mean([max(rows,key=fn)[4]==y for y,rows in W])
print("n",len(W))
print("votes (current) %.4f"%acc(lambda r:(r[1],r[5])))
for lam in (0.1,0.25,0.5,1.0):
    print("votes + %.2f (nr+ns) %.4f"%(lam,acc(lambda r:(r[1]+lam*(r[2]+r[3]),r[5]))), " votes + lam*min %.4f"%acc(lambda r:(r[1]+lam*min(r[2],r[3]),r[5])), " votes + lam*max %.4f"%acc(lambda r:(r[1]+lam*max(r[2],r[3]),r[5])))
print("nr+ns alone %.4f"%acc(lambda r:(r[2]+r[3],r[5])))
