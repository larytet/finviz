"""Kind 1: candidates = multiples of unit/2 inside the canvas. Which per-candidate count picks Finviz's level (top-1)?"""
import collections, numpy as np, math
from hz_common import windows, pxw
def nice_unit(high, low):
    step=(high-low)/10; base=10.0**math.floor(math.log10(step)); m=math.ceil(step/base)
    m=10 if m>5 else 5 if m>2 else 2 if m>1 else m; return m*base
def swings(v,k,top):
    return np.array([v[i]==(v[max(0,i-k):i+k+1].min() if top else v[max(0,i-k):i+k+1].max()) for i in range(len(v))])
scores=collections.defaultdict(lambda:[0,0]); ranks=collections.defaultdict(list); n=0
for w in windows():
    k1=[p for p in w["patterns"] if p["kind"]==1]
    if not k1: continue
    M,m=w["patternsMaxRange"],w["patternsMinRange"]; U=nice_unit(max(w["high"]),min(w["low"])); pp=(M-m)/300
    levels=np.arange(math.ceil(m/(U/2)-1e-9), math.floor(M/(U/2)+1e-9)+1)*(U/2)
    ly=np.floor((M-levels)/pp+1e-9)
    if k1[0]["y1"] not in ly: continue
    n+=1; target=int(np.flatnonzero(ly==k1[0]["y1"])[0])
    o,h,l,c=(np.array(w[k],float) for k in ("open","high","low","close")); bt,bb=np.maximum(o,c),np.minimum(o,c)
    P={k:pxw(w[k],w) for k in ("open","high","low","close")}
    sh=swings(P["high"],3,True); sl=swings(P["low"],3,False); sct=swings(np.minimum(P["open"],P["close"]),3,True); scb=swings(np.maximum(P["open"],P["close"]),3,False)
    for tol in (2,4,6):
        T=tol*pp
        feats={}
        feats[f"hl range contains (+-{tol}px)"]=[np.sum((h+T>=L)&(l-T<=L)) for L in levels]
        feats[f"body contains (+-{tol}px)"]=[np.sum((bt+T>=L)&(bb-T<=L)) for L in levels]
        feats[f"close near ({tol}px)"]=[np.sum(np.abs(c-L)<=T) for L in levels]
        feats[f"high/low swing near ({tol}px)"]=[np.sum(sh&(np.abs(h-L)<=T))+np.sum(sl&(np.abs(l-L)<=T)) for L in levels]
        feats[f"body swing near ({tol}px)"]=[np.sum(sct&(np.abs(bt-L)<=T))+np.sum(scb&(np.abs(bb-L)<=T)) for L in levels]
        feats[f"open/close near ({tol}px)"]=[np.sum(np.abs(c-L)<=T)+np.sum(np.abs(o-L)<=T) for L in levels]
        for name,v in feats.items():
            v=np.array(v,float); scores[name][0]+= int(np.argmax(v))==target; scores[name][1]+=1
            ranks[name].append(int(np.sum(v>v[target])))
print("kind 1 levels on the unit/2 grid:", n)
for name,(a,b) in sorted(scores.items(), key=lambda t:-t[1][0]):
    r=np.array(ranks[name]); print(f"  {name:32s} top-1 {a}/{b} = {a/b:.3f}   target rank median {np.median(r):.0f}, share rank<=2 {np.mean(r<=2):.2f}")
