import os, sys, glob, json, re, math, numpy as np
from scipy.stats import spearmanr
sys.path.insert(0, os.path.expanduser("~/fvr/fvtop"))
import finviz_patterns as fp, evaluate as ev
B=os.path.expanduser("~/fvr/finviz_samples")
FE={}; CTX={}
orig=fp._line_strength
def wrap(gap,line,anchor,tm):
    s=orig(gap,line,anchor,tm)
    if s is None: return s
    pv=fp._bounce_bars(gap,anchor,line.second)
    if len(pv)<2: return s
    P=CTX["P"]; vol=CTX["vol"]; sg=1 if line.kind==fp.KIND_RESISTANCE else -1
    rng=P["low"]-P["high"]; body=np.abs(P["open"]-P["close"])
    f=dict(kind=float(sg==1), cb=int((gap[anchor+1:line.second]<-3).sum()), ca=int((gap[line.second+1:]<-3).sum()),
      nearband=int((np.abs(gap[anchor:])<=7).sum()), within15=int((np.abs(gap[anchor:])<=15).sum()),
      pivvol=np.log(vol[pv].mean()/vol.mean()), pivrng=np.log(rng[pv].mean()/rng.mean()+1e-9), pivbody=np.log(body[pv].mean()/body.mean()+1e-9),
      pre_min=float(gap[:anchor].min()) if anchor>0 else 0.0, pre_cross=int((gap[:anchor]<-3).sum()), j_age=(199-line.second), i_bar=anchor,
      lastclose_gap=float(gap[-1]), maxgap=float(gap[anchor:].max()), meangap=float(gap[anchor:].mean()), price=math.log(CTX["price"]),
      logvol=math.log(vol.mean()+1), span_px=CTX["span"], flat=float(line.flat), npv=len(pv), beyond_sum=float(np.clip(-gap[anchor:],0,None).sum()),
      first_pivot_after_anchor=pv[1]-pv[0], rangepos=float(np.mean(ly_rel(line))),
      lc_close=float(sg*(P["close"][-1]-line.original(600))), lc_open=float(sg*(P["open"][-1]-line.original(600))),
      lc_wick=float(sg*((P["high"] if sg==-1 else P["low"])[-1]-line.original(600))), lc_wick_near=float(sg*((P["low"] if sg==-1 else P["high"])[-1]-line.original(600))),
      lastmove=float(abs(P["close"][-1]-P["close"][-2])), lastvol=math.log(vol[-1]/vol[:-1].mean()), mg_pos=int(np.argmax(gap[anchor:]))+anchor,
      mg_after_last=float(int(np.argmax(gap[anchor:]))+anchor>pv[-1]), beyond_after_last=int((gap[pv[-1]:]<-3).sum()),
      n_after_last=199-pv[-1], e_max_ratio=float(max(gap[a:b+1].max() for a,b in zip(pv[:-1],pv[1:]))/max(gap[anchor:].max(),1)),
      g_last5=float(gap[-5:].mean()), tm=CTX.get("tm",0) )
    FE[s]=f; return s
def ly_rel(line): return line.original(fp.X)/300.0
fp._line_strength=wrap
rows=[]
for d in ["","new_2026-12-10","new_2026-12-10b","new_2026-12-10c"]:
    for p in sorted(glob.glob(os.path.join(B,d,"*.json"))):
        if re.search(r"_(b\d+|t\d+)\.json$",p): continue
        w=json.load(open(p))
        if "_error" in w or len(w.get("close",[]))!=200 or not w.get("patterns"): continue
        hr,lr=w["patternsMaxRange"],w["patternsMinRange"]
        CTX["P"]={k:(hr-np.array(w[k][-200:],float))*300/(hr-lr) for k in ("open","high","low","close")}; CTX["vol"]=np.array(w["volume"][-200:],float)+1
        CTX["price"]=w["close"][-1]; CTX["span"]=(max(w["high"][-200:])-min(w["low"][-200:]))*300/(hr-lr)
        FE.clear(); mine=fp.detect(w["open"],w["high"],w["low"],w["close"])
        for kind in (2,3):
            m=[q for q in mine if q["kind"]==kind]; f=[q for q in w["patterns"] if q["kind"]==kind]
            if not m or not f: continue
            mt=[q for q in f if ev.same_line(m[0],q)]
            if mt and m[0]["strength"] in FE: rows.append((math.log(mt[0]["strength"])-math.log(m[0]["strength"]),FE[m[0]["strength"]]))
r=np.array([x[0] for x in rows]); r=r-r.mean(); print("n",len(r),"resid std %.3f"%r.std())
keys=list(rows[0][1].keys()); out=[]
for k in keys:
    v=np.array([x[1][k] for x in rows],float); rho=spearmanr(v,r)[0]
    A=np.c_[np.ones(len(r)),v]; c,*_=np.linalg.lstsq(A,r,rcond=None); g=1-((r-A@c)**2).sum()/((r)**2).sum()
    out.append((abs(rho),k,rho,g))
for _,k,rho,g in sorted(out,reverse=True): print(f"{k:28s} spearman {rho:+.3f}  R2 gain {g:.4f}")
