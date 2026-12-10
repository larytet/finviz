import numpy as np, collections
from load import load_windows
from feats import X, px, line_y
W = [w for w in load_windows() if w["patterns"]]
def order(s,j,top):
    n=len(s); L=R=0; k=j-1
    while k>=0 and ((s[k]>=s[j]) if top else (s[k]<=s[j])): L+=1; k-=1
    k=j+1
    while k<n and ((s[k]>=s[j]) if top else (s[k]<=s[j])): R+=1; k+=1
    return L,R
rows=[]
for w in W:
    o,c=px(w["open"],w),px(w["close"],w)
    for p in w["patterns"]:
        if p["kind"] not in (2,3) or p["y1"]==p["y2"]: continue
        top=p["kind"]==2; body=np.minimum(o,c) if top else np.maximum(o,c)
        i=int(np.flatnonzero(np.floor(X)==p["x1"])[0])
        if not (np.floor(o[i])==p["y1"] or np.floor(c[i])==p["y1"]): continue
        L,R=order(body,i,top)
        # is the anchor the extreme of the segment from i to end?
        seg_ext = body[i]==(body[i:].min() if top else body[i:].max())
        rows.append((L,R,199-i,seg_ext, p["kind"], (p["y2"]-p["y1"])))
a=np.array(rows,float)
print("anchored sloped lines", len(a))
print("left order quantiles", np.percentile(a[:,0],[10,25,50,75,90]))
print("right order quantiles", np.percentile(a[:,1],[10,25,50,75,90]))
print("anchor is extreme of [i:end] (i.e. right order reaches end):", a[:,3].mean().round(3))
print("right order / bars to end quantiles", np.percentile(a[:,1]/a[:,2],[10,25,50,75,90]).round(2))
# direction: resistance lines falling (y increasing) vs rising
for k in (2,3): m=a[:,4]==k; print("kind",k,"share falling price (dy>0)", (a[m,5]>0).mean().round(2))
