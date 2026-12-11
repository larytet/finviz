"""Side-effect-free copies of the rule functions used by validate.py."""
import numpy as np
X = np.arange(200)*600/199
def slope(a): return -(a[3]-a[1])/(a[2]-a[0])
def yat(a,x): return a[1]+(a[3]-a[1])*(x-a[0])/(a[2]-a[0])
def classify(r, s, par_tol=0.04):
    """Kind 4-11 from a resistance (x1,y1,x2,y2) and support line; None = lines cross, 0 = diverging (never reported)."""
    sr, ss = slope(r), slope(s)
    xs=max(r[0],s[0]); w0=yat(s,xs)-yat(r,xs); w1=yat(s,600)-yat(r,600)
    if w0<=0: return None, w0, w1          # crossed at the later start: not a pattern (converging past the apex at x=600 is still a pattern)
    if sr==0 and ss==0: return 11, w0, w1
    if abs(sr-ss) <= par_tol: return (9 if sr>0 else 10 if sr<0 else 11), w0, w1
    if w1 > w0: return 0, w0, w1
    if sr==0: return 6, w0, w1
    if ss==0: return 7, w0, w1
    if sr>0 and ss>0: return 4, w0, w1
    if sr<0 and ss<0: return 5, w0, w1
    return 8, w0, w1
def order(s, j, top):
    """Bars to the left / right of j for which s[j] stays the extreme (pixel space: top = minimum y)."""
    n=len(s); L=R=0; k=j-1
    while k>=0 and ((s[k]>=s[j]) if top else (s[k]<=s[j])): L+=1; k-=1
    k=j+1
    while k<n and ((s[k]>=s[j]) if top else (s[k]<=s[j])): R+=1; k+=1
    return L,R
def gaps_for(g, i0, tol=8, gap=8):
    hit=np.flatnonzero(np.abs(g[i0:])<=tol)+i0; last=-999; cl=[]
    for b in hit:
        if b-last>gap: cl.append([b])
        else: cl[-1].append(b)
        last=b
    return [min(c,key=lambda b:abs(g[b])) for c in cl]
def same(x1,y2,p): return abs(x1-p["x1"])<=6 and abs(y2-p["y2"])<=8

def pxw(v, w):
    """Exp 247: Finviz maps prices to pixels in float32."""
    f=np.float32; M,m=f(w["patternsMaxRange"]),f(w["patternsMinRange"])
    return ((M-np.asarray(v,dtype=f))*f(300)/(M-m)).astype(float)

def original_lines(w):
    """Map id(line record) -> (x_start, y_start, slope) of the ORIGINAL line before channel slope averaging.
    Channel lines (members of kinds 9/10/11) are de-rotated about the midpoint of x1..600 so that both start on an open/close price
    (choosing the open/close combination that best satisfies o_r/L_r + o_s/L_s = 0). Other lines are returned unchanged."""
    P = {k: pxw(w[k], w) for k in ("open", "close")}
    lines = [p for p in w["patterns"] if p["kind"] in (2, 3)]
    out = {id(p): (X[int(np.flatnonzero(np.floor(X) == p["x1"])[0])], p["y1"] + 0.5, (p["y2"] - p["y1"]) / (p["x2"] - p["x1"])) for p in lines}
    key = {(p["x1"], p["y1"], p["x2"], p["y2"]): p for p in lines}
    for q in w["patterns"]:
        if q["kind"] not in (9, 10, 11):
            continue
        r = key.get((q["x1"], q["y1"], q["x2"], q["y2"])); s = key.get((q["x3"], q["y3"], q["x4"], q["y4"]))
        if not r or not s:
            continue
        best = None
        for pr in ("open", "close"):
            for ps in ("open", "close"):
                xr, yr, br = out[id(r)][0], r["y1"] + 0.5, (r["y2"] - r["y1"]) / (r["x2"] - r["x1"])
                xs, ys, bs = out[id(s)][0], s["y1"] + 0.5, (s["y2"] - s["y1"]) / (s["x2"] - s["x1"])
                ir = int(np.flatnonzero(np.floor(X) == r["x1"])[0]); is_ = int(np.flatnonzero(np.floor(X) == s["x1"])[0])
                orr = P[pr][ir] - yr; os_ = P[ps][is_] - ys; Lr = 600 - xr; Ls = 600 - xs
                mis = abs(orr / Lr + os_ / Ls)
                if best is None or mis < best[0]:
                    best = (mis, (xr, P[pr][ir], br - 2 * orr / Lr), (xs, P[ps][is_], bs - 2 * os_ / Ls))
        out[id(r)] = best[1]; out[id(s)] = best[2]
    return out

def line_from(orig, x=X):
    x0, y0, b = orig
    return y0 + b * (x - x0)

import math
def nice_unit(high, low, intervals=10):
    """Gridline spacing of the canvas (the unit used by nice_range)."""
    step=(high-low)/intervals; base=10.0**math.floor(math.log10(step)); m=math.ceil(step/base)
    m=10 if m>5 else 5 if m>2 else 2 if m>1 else m
    return m*base

def half_grid_index(price, U):
    return round(price/(U/2))

def kind1_level(w, K=15):
    """Approximate kind 1 level (pixel y): the half-gridline whose band collects the most major body swings (extreme for >= K bars
    both sides), ties to the level nearest the last close. Returns floor pixel y or None."""
    M,m=w["patternsMaxRange"],w["patternsMinRange"]; U=nice_unit(max(w["high"]),min(w["low"])); pp=(M-m)/300
    o,c=np.array(w["open"],float),np.array(w["close"],float); bt,bb=np.maximum(o,c),np.minimum(o,c)
    D={}
    for j in range(len(c)):
        for v,top in ((bt[j],True),(bb[j],False)):
            s=-bt if top else bb
            if min(order(s,j,True))>=K: D.setdefault(half_grid_index(v,U),[]).append(j)
    if not D: return None
    k=max(D,key=lambda k:(len(D[k]),-abs(k*U/2-c[-1])))
    return math.floor((M-k*U/2)/pp+1e-9)

def select_line(w, kind, recent=60, minA=10, max_cross=6, tol=3, snap=True):
    """Exp. 44 selection, plus half-gridline snapping: if anchor and second point round to the same U/2 level, the line is flat there.
    Returns (touches, length, x1, y2_px)."""
    M,m=w["patternsMaxRange"],w["patternsMinRange"]; U=nice_unit(max(w["high"]),min(w["low"])); pp=(M-m)/300
    o,c=pxw(w["open"],w),pxw(w["close"],w); top=kind==2; s=np.minimum(o,c) if top else np.maximum(o,c); sg=1 if top else -1
    price=M-s*pp
    ords=[order(s,j,top) for j in range(200)]; j=max(range(200-recent,200),key=lambda j:ords[j][0]); C=[]
    for i in range(0,j-2):
        if min(ords[i])<minA: continue
        if snap and half_grid_index(price[i],U)==half_grid_index(price[j],U):
            y=(M-half_grid_index(price[i],U)*U/2)/pp; ly=np.full(200,y)
        else:
            a=(s[j]-s[i])/(X[j]-X[i]); ly=s[i]+a*(X-X[i])
        g=sg*(s-ly)
        if (g[i:]<-tol).sum()>max_cross: continue
        C.append((len(gaps_for(g,i)),600-X[i],int(np.floor(X[i])),ly[-1]+(ly[-1]-ly[-2])*0 if True else 0))
    return max(C) if C else None

W101=(-1.8,-0.6,0.7,1.6,0.5,0.8,1.7,-5.2,3.1)
W101_SET1=(-2.074,-0.535,0.888,1.694,0.561,0.581,1.773,-6.126,3.524)
def pair_table(w, kind, recent=60, minA=10, minJ=3, snap=True, W=W101):
    """All candidate pairs with exp-101 score: list of dicts(i, j, score, x1, y2, cb, ca, t, flat)."""
    M,m=w["patternsMaxRange"],w["patternsMinRange"]; U=nice_unit(max(w["high"]),min(w["low"])); pp=(M-m)/300
    o,c=pxw(w["open"],w),pxw(w["close"],w); top=kind==2; s=np.minimum(o,c) if top else np.maximum(o,c); sg=1 if top else -1
    price=M-s*pp; ords=[order(s,k,top) for k in range(200)]
    I=[k for k in range(200) if min(ords[k])>=minA]
    J=[k for k in range(200-recent,200) if min(ords[k])>=minJ or (k>=200-minJ and ords[k][0]>=minJ)]
    out=[]
    for i in I:
        for j in J:
            if j-i<5: continue
            flat=snap and half_grid_index(price[i],U)==half_grid_index(price[j],U)
            if flat: ly=np.full(200,(M-half_grid_index(price[i],U)*U/2)/pp)
            else:
                a=(s[j]-s[i])/(X[j]-X[i]); ly=s[i]+a*(X-X[i])
            g=sg*(s-ly); cb=int((g[i+1:j]<-3).sum()); ca=int((g[j+1:]<-3).sum())
            idx=np.flatnonzero(np.abs(g[i:])<=8)+i; t=1+int((np.diff(idx)>8).sum()) if len(idx) else 0
            sc=(W[0]*np.log1p(cb)+W[1]*np.log1p(ca)+W[2]*t+W[3]*(600-X[i])/600+W[4]*np.log1p(min(ords[i]))+W[5]*np.log1p(ords[i][0])
                +W[6]*np.log1p(ords[j][1])+W[7]*(199-j)/60+W[8]*(j-i)/200)
            out.append(dict(i=i,j=j,score=sc,x1=int(np.floor(X[i])),y2=ly[-1],cb=cb,ca=ca,t=t,flat=flat,oi=ords[i],oj=ords[j]))
    return out

def select_line_score(w, kind, recent=60, minA=10, minJ=3, snap=True, W=W101):
    """Exp. 101 selection: best pair of pair_table. Returns (score, length, x1, y2_px)."""
    T=pair_table(w,kind,recent,minA,minJ,snap,W)
    if not T: return None
    b=max(T,key=lambda d:d["score"]); return (b["score"],600-X[b["i"]],b["x1"],b["y2"])

def select_line_rule(w, kind, L=15, K=8, minA=10, tol=5, max_cross=2, snap=True):
    """Exp. 121 two-step rule (no fitted weights):
    j = latest body swing with >= L bars on the left and >= K bars on the right not exceeding it;
    i = earliest body swing (extreme for >= minA bars on both sides) such that the line i->j has at most max_cross bodies
        crossing it by more than tol px between i and j. Half-gridline snapping as in select_line. Returns (0, length, x1, y2_px)."""
    M,m=w["patternsMaxRange"],w["patternsMinRange"]; U=nice_unit(max(w["high"]),min(w["low"])); pp=(M-m)/300
    o,c=pxw(w["open"],w),pxw(w["close"],w); top=kind==2; s=np.minimum(o,c) if top else np.maximum(o,c); sg=1 if top else -1
    price=M-s*pp; ords=[order(s,k,top) for k in range(200)]
    J=[k for k in range(199,-1,-1) if ords[k][0]>=L and ords[k][1]>=K]
    if not J: return None
    j=J[0]
    for i in range(0,j-4):
        if min(ords[i])<minA: continue
        a=(s[j]-s[i])/(X[j]-X[i]); ly=s[i]+a*(X-X[i]); g=sg*(s-ly)
        if int((g[i+1:j]<-tol).sum())<=max_cross:
            if snap and half_grid_index(price[i],U)==half_grid_index(price[j],U): ly=np.full(200,(M-half_grid_index(price[i],U)*U/2)/pp)
            return (0,600-X[i],int(np.floor(X[i])),ly[-1])
    return None

def shape_kind(w, p, T=16, Lmax=400):
    """Exp. 129: kinds 12-15 for a flat kind 2/3 line p with >= 2 bounces. Labelled iff its level is within T px of the window's most
    extreme body (highest body top for resistance, lowest body bottom for support) and its drawn length is <= Lmax px.
    Kind = 12/13 (double top/bottom) for 2 bounces, 14/15 (multiple) for 3+. Returns kind or None."""
    if p["kind"] not in (2,3) or p["y1"]!=p["y2"] or p["bounces"]<2: return None
    M,m=w["patternsMaxRange"],w["patternsMinRange"]; pp=(M-m)/300; top=p["kind"]==2
    o,c=np.array(w["open"],float),np.array(w["close"],float); lvl=M-(p["y1"]+0.5)*pp
    d=((np.maximum(o,c).max()-lvl) if top else (lvl-np.minimum(o,c).min()))/pp
    if d<=T and 600-p["x1"]<=Lmax: return (12 if top else 13)+(2 if p["bounces"]>=3 else 0)
    return None

def pattern_bounces(res_touches, sup_touches, res_anchor, sup_anchor, skip_last=2):
    """Exp. 146: kinds 4-11 bounces = runs of alternation between the two lines' touches, from the later line's start, ignoring the
    last 2 bars, at least 3."""
    later=max(res_anchor,sup_anchor)
    s=sorted([(b,0) for b in res_touches]+[(b,1) for b in sup_touches]); s=[t for t in s if later<=t[0]<200-skip_last]
    return max(3, 1+sum(1 for a,b in zip(s,s[1:]) if a[1]!=b[1]) if s else 0)

def pattern_reported(res_touches, sup_touches, res_anchor, sup_anchor):
    """Exp. 147: >= 3 alternation runs from the later start, and starts within 80 bars or >= 2 earlier-line touches before the later start."""
    later=max(res_anchor,sup_anchor)
    s=sorted([(b,0) for b in res_touches]+[(b,1) for b in sup_touches]); s=[t for t in s if t[0]>=later]
    runs=1+sum(1 for a,b in zip(s,s[1:]) if a[1]!=b[1]) if s else 0
    early=res_touches if res_anchor<=sup_anchor else sup_touches
    return runs>=3 and (abs(res_anchor-sup_anchor)<=80 or sum(b<later for b in early)>=2)
