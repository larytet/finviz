import numpy as np, collections
from hz_common import windows, X, pxw
from rules import classify, original_lines, gaps_for, line_from
rows=[]
for w in windows():
    R=[p for p in w["patterns"] if p["kind"]==2]; S=[p for p in w["patterns"] if p["kind"]==3]
    pats={(q["x1"],q["y1"],q["x2"],q["y2"],q["x3"],q["y3"],q["x4"],q["y4"]) for q in w["patterns"] if 4<=q["kind"]<=11}
    O=original_lines(w); Po,Pc=pxw(w["open"],w),pxw(w["close"],w); T={}
    for p in R+S:
        i=int(np.flatnonzero(np.floor(X)==p["x1"])[0]); sg=1 if p["kind"]==2 else -1
        body=np.minimum(Po,Pc) if sg==1 else np.maximum(Po,Pc); g=sg*(body-line_from(O[id(p)])); T[id(p)]=(gaps_for(g,i),i)
    for r in R:
        for s in S:
            k,w0,w1=classify((r["x1"],r["y1"],r["x2"],r["y2"]),(s["x1"],s["y1"],s["x2"],s["y2"]))
            if not k: continue
            rep=(r["x1"],r["y1"],r["x2"],r["y2"],s["x1"],s["y1"],s["x2"],s["y2"]) in pats
            (ta,ia),(tb,ib)=T[id(r)],T[id(s)]; later=max(ia,ib)
            seq=sorted([(b,0) for b in ta]+[(b,1) for b in tb]); seq=[t for t in seq if later<=t[0]]
            runs=1+sum(1 for a,b in zip(seq,seq[1:]) if a[1]!=b[1]) if seq else 0
            first_line=seq[0][1] if seq else -1; later_line=0 if ia>=ib else 1
            pre_e=[t for t in sorted([(b,0) for b in ta]+[(b,1) for b in tb]) if t[0]<later]
            rows.append(dict(rep=rep,runs=runs,k=k,gap=abs(ia-ib),w0=w0,ratio=w1/w0,ntouch=len(seq),
                             earlier_touches_before=len(pre_e), earlier_len=200-min(ia,ib), later_len=200-later))
G=[r for r in rows if r["runs"]==3]; P=[r for r in G if r["rep"]]; N=[r for r in G if not r["rep"]]
print("runs==3: reported",len(P),"not",len(N))
for k in ("k","gap","w0","ratio","ntouch","earlier_touches_before","earlier_len","later_len"):
    a=np.array([r[k] for r in P],float); b=np.array([r[k] for r in N],float)
    print(f"  {k:24s} rep {np.round(np.percentile(a,[0,10,50,90,100]),2)}  not {np.round(np.percentile(b,[0,10,50,90,100]),2)}")
import itertools
n=len(rows); base=sum((r["runs"]>=3)==r["rep"] for r in rows)/n; print("\nall valid pairs",n,"runs>=3 alone",round(base,3))
res=[]
for mr,g,f in itertools.product((3,4),(60,80,100,120,140,200),(0,0.2,0.3,0.4,0.5)):
    pr=lambda r:(r["runs"]>=3) and (r["gap"]<=g) and (r["later_len"]/r["earlier_len"]>=f)
    res.append((sum(pr(r)==r["rep"] for r in rows)/n,g,f))
    pr2=lambda r:(r["runs"]>=mr) or ((r["runs"]>=3) and (r["gap"]<=g) and (r["later_len"]/r["earlier_len"]>=f))
    res.append((sum(pr2(r)==r["rep"] for r in rows)/n,("runs>=%d or"%mr,g),f))
for r in sorted(res,key=lambda t:-t[0])[:8]: print("  acc %.3f  gap<= %s  later/earlier>= %s"%r)
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.model_selection import cross_val_score
names=["k","gap","w0","ratio","ntouch","earlier_touches_before","earlier_len","later_len"]
Xg=np.array([[r[k] for k in names] for r in G],float); yg=np.array([r["rep"] for r in G])
for d in (1,2,3):
    t=DecisionTreeClassifier(max_depth=d,min_samples_leaf=10); print("depth",d,"CV acc on runs==3:",cross_val_score(t,Xg,yg,cv=5).mean().round(3))
t=DecisionTreeClassifier(max_depth=2,min_samples_leaf=10).fit(Xg,yg); print(export_text(t,feature_names=names))
print()
def acc(f): return sum(f(r)==r["rep"] for r in rows)/n
print("V1 runs>=3 and (gap<=80 or earlier touches before later start >=2):", round(acc(lambda r:r["runs"]>=3 and (r["gap"]<=80 or r["earlier_touches_before"]>=2)),3))
print("V1b runs>=4 or V1:", round(acc(lambda r:r["runs"]>=4 or (r["runs"]>=3 and (r["gap"]<=80 or r["earlier_touches_before"]>=2))),3))
for g in (60,70,80,90,100):
    print(f"  V1 gap<={g}:", round(acc(lambda r,g=g:r["runs"]>=3 and (r["gap"]<=g or r["earlier_touches_before"]>=2)),3))
