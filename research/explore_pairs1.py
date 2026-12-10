import collections, numpy as np
from hz_common import windows, X
from rules import order
from pairs_common import identified_pairs
R=collections.Counter(); n=0; Q=collections.defaultdict(list)
for w in windows():
    for d in identified_pairs(w):
        n+=1; i,j,top,s=d["i"],d["j"],d["top"],d["body"]; sg=1 if top else -1
        a=(s[j]-d["ya"])/(X[j]-X[i]); ly=d["ya"]+a*(X-X[i]); g=sg*(s-ly)
        oi,oj=order(s,i,top),order(s,j,top)
        between=g[i+1:j]; after=g[j+1:]
        R["no body crosses between i and j (>0.5px)"]+= (between<-0.5).sum()==0
        R["no body crosses after j (>0.5px)"]+= (after<-0.5).sum()==0
        R["i is extreme of [i,j]"]+= s[i]==(s[i:j+1].min() if top else s[i:j+1].max())
        R["i is extreme of [i,end]"]+= s[i]==(s[i:].min() if top else s[i:].max())
        R["j is extreme of [j,end]"]+= s[j]==(s[j:].min() if top else s[j:].max())
        R["j is a swing (order>=1 both sides)"]+= min(oj)>=1
        R["j is a swing (order>=3 both sides)"]+= min(oj)>=3
        R["i order>=10 both sides"]+= min(oi)>=10
        R["j within last 60 bars"]+= j>=140
        # j = tangent point from i (hull)
        js=np.arange(i+1,200); sl=(s[js]-d["ya"])/(X[js]-X[i]); jt=js[np.argmin(sl) if top else np.argmax(sl)]
        R["j = hull tangent from i over all later bars"]+= jt==j
        js2=np.arange(i+1,j+1); sl2=(s[js2]-d["ya"])/(X[js2]-X[i]); R["line is hull tangent on [i, j]"]+= js2[np.argmin(sl2) if top else np.argmax(sl2)]==j
        # i = tangent from j looking back
        is_=np.arange(0,j); sl3=(s[j]-s[is_])/(X[j]-X[is_]); it=is_[np.argmax(sl3) if top else np.argmin(sl3)]
        R["i = hull tangent from j over all earlier bars"]+= it==i
        Q["j-i bars"].append(j-i); Q["oi left"].append(oi[0]); Q["oi right"].append(oi[1]); Q["oj left"].append(oj[0]); Q["oj right"].append(oj[1]); Q["crosses after j"].append(int((after<-0.5).sum())); Q["crosses between"].append(int((between<-0.5).sum()))
print("identified pairs:", n)
for k,v in sorted(R.items(), key=lambda t:-t[1]): print(f"  {k:46s} {v/n:.3f}")
for k,v in Q.items(): print(f"  {k:16s} quantiles 10/25/50/75/90: {np.percentile(v,[10,25,50,75,90])}")
