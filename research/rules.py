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
    return (w["patternsMaxRange"]-np.asarray(v,float))*300/(w["patternsMaxRange"]-w["patternsMinRange"])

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
