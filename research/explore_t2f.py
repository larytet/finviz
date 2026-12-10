exec(open("explore_t2d.py").read().split("import collections")[0])
import collections, numpy as np
G=collections.defaultdict(list)
for r in rows: G[(r[3],round(r[6]["lv"],6),round(r[7]["lv"],6),round(r[6]["rng"],3),round(r[7]["rng"],3))].append(r)
res=[]
for k,R in G.items():
    k1=[r for r in R if r[2]==1]
    if not k1: continue
    c=k1[0][0]
    for r in R:
        if r[2]==1: continue
        pa=r[4]; sl=(pa["y2"]-pa["y1"])/(600-pa["x1"]); flat=pa["y1"]==pa["y2"]
        res.append((r[0]-c, flat, sl, r[1]["dgc"] if "dgc" in r[1] else r[1]["gc"], r[1]["absgc"], r[6]["gc"], r[7]["gc"], 600-pa["x1"], pa["kind"], r[0], c))
A=np.array([x[:1]+x[2:] for x in res],float); flat=np.array([x[1] for x in res])
print("lines:",len(A)," flat:",flat.sum())
print("flat lines: residual dlog after removing kind-1 common factor: mean %.4f std %.4f (raw std %.4f)"%(A[flat,0].mean(),A[flat,0].std(),A[flat,8].std()))
S=~flat; r=A[S,0]
print("sloped: residual std %.4f, raw std %.4f"%(r.std(),A[S,8].std()))
for nm,x in (("slope",A[S,1]),("dgc",A[S,2]),("d|gc|",A[S,3]),("slope*dgc",A[S,1]*A[S,2]),("dgc/L",A[S,2]/A[S,6]),("d|gc|/L",A[S,3]/A[S,6]),("dlog|gc|",np.log1p(np.abs(A[S,5]))-np.log1p(np.abs(A[S,4])))):
    print(f"  corr residual vs {nm:10s} {np.corrcoef(x,r)[0,1]:+.3f}")
