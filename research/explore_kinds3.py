import numpy as np, collections
from load import load_windows
W = [w for w in load_windows() if w["patterns"]]
def slope(a): return -(a[3]-a[1])/(a[2]-a[0])
def yat(a,x): return a[1]+(a[3]-a[1])*(x-a[0])/(a[2]-a[0])
def classify(r, s, par_tol):
    sr, ss = slope(r), slope(s)
    xs=max(r[0],s[0]); w0=yat(s,xs)-yat(r,xs); w1=yat(s,600)-yat(r,600)
    if w0<=0 or w1<=0: return None, w0, w1
    if sr==0 and ss==0: return 11, w0, w1
    if abs(sr-ss) <= par_tol: return (9 if sr>0 else 10 if sr<0 else 11), w0, w1
    if w1 > w0: return 0, w0, w1          # diverging
    if sr==0: return 6, w0, w1
    if ss==0: return 7, w0, w1
    if sr>0 and ss>0: return 4, w0, w1
    if sr<0 and ss<0: return 5, w0, w1
    return 8, w0, w1
# parallel threshold scan: reported channels vs others
rows=[]
for w in W:
    for p in w["patterns"]:
        if 4<=p["kind"]<=11:
            r=(p["x1"],p["y1"],p["x2"],p["y2"]); s=(p["x3"],p["y3"],p["x4"],p["y4"]); rows.append((p["kind"],abs(slope(r)-slope(s))))
a=np.array(rows); print("|sr-ss| channels max", a[a[:,0]>=9,1].max().round(4), " non-channel min", a[a[:,0]<9,1].min().round(4))
for tol in (0.01,0.02,0.03,0.04,0.05):
    ok=n=0; pair_stats=collections.Counter()
    for w in W:
        R=[p for p in w["patterns"] if p["kind"]==2]; S=[p for p in w["patterns"] if p["kind"]==3]
        rep={((p["x1"],p["y1"],p["x2"],p["y2"]),(p["x3"],p["y3"],p["x4"],p["y4"])):p["kind"] for p in w["patterns"] if 4<=p["kind"]<=11}
        for pr in R:
            for ps in S:
                r=(pr["x1"],pr["y1"],pr["x2"],pr["y2"]); s=(ps["x1"],ps["y1"],ps["x2"],ps["y2"])
                k,_,_=classify(r,s,tol); got=rep.get((r,s))
                pair_stats[(k if k in (None,0) else "pattern", got is not None)]+=1
                if got is not None: n+=1; ok+= k==got
    print(f"tol {tol}: kind accuracy on reported {ok}/{n};  pairs (predicted, reported): {dict(pair_stats)}")
