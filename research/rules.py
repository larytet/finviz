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
