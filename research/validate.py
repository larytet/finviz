"""Out-of-sample check of every rule found so far. Usage: python validate.py DIR (DIR with daily_<T>.json 200-bar windows; *_b<N>.json are skipped)."""
import glob, json, os, re, sys, math, numpy as np
from feats import X, px, line_y
from touches import touch_clusters
from rules import classify, same, order, gaps_for, original_lines, line_from, pxw, nice_unit, half_grid_index, kind1_level, select_line as select_line_snap, select_line_score, W101_SET1, select_line_rule, shape_kind, pattern_bounces, pattern_reported
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import finviz_patterns as fp
def load(d):
    out=[]
    for p in sorted(glob.glob(os.path.join(d,"daily_*.json"))):
        if re.search(r"_(b\d+|t\d+)\.json$", os.path.basename(p)): continue
        w=json.load(open(p))
        if "_error" in w or len(w.get("close",[]))!=200 or not w.get("patterns"): continue
        out.append(w)
    return out
def st(v): return 2 if v>50 else 1 if v>10 else 0 if v>=-12 else -1 if v>=-50 else -2
COEF=np.array([11.817,-3.072,0.741,0.347,-0.757,-1.619])
COEF_POOLED=np.array([10.709,-2.519,0.609,0.342,-0.650,-1.333])   # exp. 69, original lines, sets 1+2
def select_line(w, kind, recent=60, minA=10, max_cross=6, tol=3):
    o,c=px(w["open"],w),px(w["close"],w); top=kind==2; s=np.minimum(o,c) if top else np.maximum(o,c); sg=1 if top else -1
    ords=[order(s,j,top) for j in range(200)]; j=max(range(200-recent,200),key=lambda j:ords[j][0]); C=[]
    for i in range(0,j-2):
        if min(ords[i])<minA: continue
        a=(s[j]-s[i])/(X[j]-X[i]); ly=s[i]+a*(X-X[i]); g=sg*(s-ly)
        if (g[i:]<-tol).sum()>max_cross: continue
        C.append((len(gaps_for(g,i)),600-X[i],int(np.floor(X[i])),s[i]+a*(600-X[i])))
    return max(C) if C else None
def main(d):
    W=load(d); M={}
    def add(k,ok): a=M.setdefault(k,[0,0]); a[0]+=bool(ok); a[1]+=1
    sy=[]; sp=[]; sy2=[]; sp2=[]
    for w in W:
        add("price range (nice_range)", abs(fp.nice_range(max(w["high"]),min(w["low"]))[0]-w["patternsMinRange"])<1e-6 and abs(fp.nice_range(max(w["high"]),min(w["low"]))[1]-w["patternsMaxRange"])<1e-6)
        c=px(w["close"],w); L={(p["x1"],p["y1"],p["x2"],p["y2"]):p for p in w["patterns"] if p["kind"] in (2,3)}
        for p in w["patterns"]:
            k=p["kind"]
            if k in (2,3):
                add("x1 = floor(bar*600/199)", np.any(np.floor(X)==p["x1"]))
                ly=line_y(p,np.array([600.0]))[0]; add("status kinds 2,3", st((c[-1]-ly) if k==2 else (ly-c[-1]))==p["status"])
                reps,g,i0=touch_clusters(w,p); add("bounces kinds 2,3 (exact)", len(reps)==p["bounces"])
                if len(reps)==p["bounces"] and len(reps)>=2:
                    t=X[np.array(reps)]; dd=np.diff(t); segs=[g[a:b+1].max() for a,b in zip(reps[:-1],reps[1:])]; Lx=600-p["x1"]
                    f=np.r_[1,len(reps),np.log(dd).sum(),np.sum(np.log(np.array(segs)+1)),np.log(Lx),abs(p["y2"]-p["y1"])/Lx]
                    sy.append(math.log(p["strength"])); sp.append(COEF@f)
                if p["y1"]!=p["y2"]:
                    i=int(np.flatnonzero(np.floor(X)==p["x1"])[0]); add("sloped anchor y1 = floor(open|close px)", np.floor(px(w["open"],w)[i])==p["y1"] or np.floor(c[i])==p["y1"])
            elif k==1:
                add("status kind 1", st(abs(c[-1]-p["y1"]))==p["status"])
            elif 4<=k<=11:
                a=L.get((p["x1"],p["y1"],p["x2"],p["y2"])); b=L.get((p["x3"],p["y3"],p["x4"],p["y4"]))
                add("kinds 4-11: components are shown lines", a and b)
                if a and b:
                    add("kinds 4-11: strength = sqrt(Sa*Sb)", abs(math.sqrt(a["strength"]*b["strength"])-p["strength"])<=1e-3*p["strength"])
                    add("kinds 4-11: status = min", p["status"]==min(a["status"],b["status"]))
                    _O=original_lines(w); _Po,_Pc=pxw(w["open"],w),pxw(w["close"],w); _T=[]
                    for _p in (a,b):
                        _i=int(np.flatnonzero(np.floor(X)==_p["x1"])[0]); _sg=1 if _p["kind"]==2 else -1
                        _body=np.minimum(_Po,_Pc) if _sg==1 else np.maximum(_Po,_Pc); _g=_sg*(_body-line_from(_O[id(_p)])); _T.append((gaps_for(_g,_i),_i,fp._bounce_bars(_g,_i,-1)))
                    add("kinds 4-11: bounces = alternation runs (exp 146)", pattern_bounces(_T[0][0],_T[1][0],_T[0][1],_T[1][1])==p["bounces"])
                    add("kinds 4-11: bounces = alternation runs of pivots (exp 209)", pattern_bounces(_T[0][2],_T[1][2],_T[0][1],_T[1][1])==p["bounces"])
                    add("kinds 4-11: kind from slopes", classify((p["x1"],p["y1"],p["x2"],p["y2"]),(p["x3"],p["y3"],p["x4"],p["y4"]),0.04)[0]==k)
        O=original_lines(w); Po,Pc=pxw(w["open"],w),pxw(w["close"],w)
        _pats={(q["x1"],q["y1"],q["x2"],q["y2"],q["x3"],q["y3"],q["x4"],q["y4"]) for q in w["patterns"] if 4<=q["kind"]<=11}; _TT={}
        for _p in [q for q in w["patterns"] if q["kind"] in (2,3)]:
            _i=int(np.flatnonzero(np.floor(X)==_p["x1"])[0]); _sg=1 if _p["kind"]==2 else -1
            _body=np.minimum(Po,Pc) if _sg==1 else np.maximum(Po,Pc); _TT[id(_p)]=(gaps_for(_sg*(_body-line_from(O[id(_p)])),_i),_i)
        for _r in [q for q in w["patterns"] if q["kind"]==2]:
            for _s in [q for q in w["patterns"] if q["kind"]==3]:
                if not classify((_r["x1"],_r["y1"],_r["x2"],_r["y2"]),(_s["x1"],_s["y1"],_s["x2"],_s["y2"]))[0]: continue
                add("kinds 4-11: valid line pair reported or not (exp 147)", pattern_reported(_TT[id(_r)][0],_TT[id(_s)][0],_TT[id(_r)][1],_TT[id(_s)][1])==((_r["x1"],_r["y1"],_r["x2"],_r["y2"],_s["x1"],_s["y1"],_s["x2"],_s["y2"]) in _pats))
        U=nice_unit(max(w["high"]),min(w["low"])); ppx=(w["patternsMaxRange"]-w["patternsMinRange"])/300; Mx=w["patternsMaxRange"]
        k1=[q for q in w["patterns"] if q["kind"]==1]
        if k1:
            add("kind 1 level on a half-gridline", math.floor((Mx-half_grid_index(Mx-(k1[0]["y1"]+0.5)*ppx,U)*U/2)/ppx+1e-9)==k1[0]["y1"])
            add("kind 1 level chosen (major-swing rule)", kind1_level(w)==k1[0]["y1"])
        for q in w["patterns"]:
            if q["kind"] in (2,3) and q["y1"]==q["y2"]:
                lev=half_grid_index(Mx-(q["y1"]+0.5)*ppx,U); i=int(np.flatnonzero(np.floor(X)==q["x1"])[0])
                add("flat line on a half-gridline", math.floor((Mx-lev*U/2)/ppx+1e-9)==q["y1"])
                add("flat line start bar open|close rounds to its level", any(half_grid_index(v,U)==lev for v in (w["open"][i],w["close"][i])))
        for q in w["patterns"]:
            if q["kind"] in (9,10):
                ir=int(np.flatnonzero(np.floor(X)==q["x1"])[0]); is_=int(np.flatnonzero(np.floor(X)==q["x3"])[0]); Lr,Ls=600-X[ir],600-X[is_]
                mis=min(abs((a-(q["y1"]+0.5))/Lr+(b-(q["y3"]+0.5))/Ls)*max(Lr,Ls) for a in (Po[ir],Pc[ir]) for b in (Po[is_],Pc[is_]))
                add("channels: slope-averaging condition <= 1 px", mis<=1)
        for p in w["patterns"]:
            if p["kind"] in (2,3):
                i=int(np.flatnonzero(np.floor(X)==p["x1"])[0]); top=p["kind"]==2; sgn=1 if top else -1
                body=np.minimum(Po,Pc) if top else np.maximum(Po,Pc); ly=line_from(O[id(p)]); g=sgn*(body-ly); reps=gaps_for(g,i)
                add("bounces kinds 2,3 exact (original lines)", len(reps)==p["bounces"])
                add("bounces exact, original lines, last 3 bars ignored, tol 9 (exp 128)", len(gaps_for(g[:197],i,tol=9))==p["bounces"])
                add("bounces exact, original lines, pivots (exp 208, 222)", max(2,len(fp._bounce_bars(g,i,-1)))==p["bounces"])
                if p["y1"]==p["y2"] and p["bounces"]>=2:
                    sk=shape_kind(w,p); lab=[q["kind"] for q in w["patterns"] if 12<=q["kind"]<=15 and q["x1"]==p["x1"] and q["y1"]==p["y1"]]
                    add("kinds 12-15: label present/absent and kind (exp 129)", (sk is None and not lab) or (sk is not None and lab==[sk]))
                if len(reps)==p["bounces"] and len(reps)>=2:
                    t=X[np.array(reps)]; dd=np.diff(t); segs=[g[a:b+1].max() for a,b in zip(reps[:-1],reps[1:])]; Lx=600-X[i]
                    sy2.append(math.log(p["strength"])); sp2.append(COEF_POOLED@np.r_[1,len(reps),np.log(dd).sum(),np.sum(np.log(np.array(segs)+1)),np.log(Lx),abs(ly[-1]-ly[i])/Lx])
        for kind in (2,3):
            Lk=[p for p in w["patterns"] if p["kind"]==kind]
            if not Lk: continue
            best=max(Lk,key=lambda p:p["strength"]); s=select_line(w,kind)
            add("selection: top-1 = Finviz strongest line", s is not None and same(s[2],s[3],best))
            s2=select_line_snap(w,kind); add("selection with half-gridline snapping", s2 is not None and same(s2[2],s2[3],best))
            s3=select_line_score(w,kind); add("selection, linear pair score (exp 101)", s3 is not None and same(s3[2],s3[3],best))
            s4=select_line_score(w,kind,W=W101_SET1); add("selection, pair score fit on set 1 only", s4 is not None and same(s4[2],s4[3],best))
            s5=select_line_rule(w,kind); add("selection, two-step rule (exp 121)", s5 is not None and same(s5[2],s5[3],best))
    print(f"windows: {len(W)} from {d}")
    for k,(a,n) in M.items(): print(f"  {k:42s} {a:4d}/{n:<4d} = {a/n:.3f}")
    sy,sp=np.array(sy),np.array(sp); print(f"  strength formula (fixed coefficients) R^2 on log strength: {1-((sy-sp)**2).sum()/((sy-sy.mean())**2).sum():.3f}  (n={len(sy)}, corr {np.corrcoef(sy,sp)[0,1]:.3f})")
    sy2,sp2=np.array(sy2),np.array(sp2); print(f"  strength pooled formula on original lines R^2: {1-((sy2-sp2)**2).sum()/((sy2-sy2.mean())**2).sum():.3f}  (n={len(sy2)})")
if __name__=="__main__": main(sys.argv[1])
