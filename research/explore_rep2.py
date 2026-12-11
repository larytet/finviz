import os, sys, numpy as np, itertools, collections
sys.path.insert(0, os.path.expanduser("~/fvr/fvtop"))
import finviz_patterns as fp
from hz_common import windows
from rules import X, pxw, classify, original_lines, line_from, gaps_for
P=[]
for w in windows():
    O=original_lines(w); Po,Pc=pxw(w["open"],w),pxw(w["close"],w)
    pats={(q["x1"],q["y1"],q["x2"],q["y2"],q["x3"],q["y3"],q["x4"],q["y4"]) for q in w["patterns"] if 4<=q["kind"]<=11}
    T={}
    for p in [q for q in w["patterns"] if q["kind"] in (2,3)]:
        i=int(np.flatnonzero(np.floor(X)==p["x1"])[0]); sg=1 if p["kind"]==2 else -1
        body=np.minimum(Po,Pc) if sg==1 else np.maximum(Po,Pc); g=sg*(body-line_from(O[id(p)]))
        T[id(p)]=(gaps_for(g,i),fp._bounce_bars(g,i,-1),i,p["strength"],p["bounces"])
    for r in [q for q in w["patterns"] if q["kind"]==2]:
        for s in [q for q in w["patterns"] if q["kind"]==3]:
            k=classify((r["x1"],r["y1"],r["x2"],r["y2"]),(s["x1"],s["y1"],s["x2"],s["y2"]))
            if not k[0]: continue
            lab=(r["x1"],r["y1"],r["x2"],r["y2"],s["x1"],s["y1"],s["x2"],s["y2"]) in pats
            P.append((lab,T[id(r)],T[id(s)],k[0],k[1],k[2]))
print("valid pairs",len(P),"reported share %.3f"%np.mean([p[0] for p in P]))
def runs(rt,st,later,skip=0):
    s=sorted([(b,0) for b in rt]+[(b,1) for b in st]); s=[t for t in s if later<=t[0]<200-skip]
    return 1+sum(1 for a,b in zip(s,s[1:]) if a[1]!=b[1]) if s else 0
def rule(p,src,R,G,E):
    lab,a,b=p[0],p[1],p[2]; ra,sa=a[2],b[2]; later=max(ra,sa)
    rt,st=(a[0],b[0]) if src=="clu" else (a[1],b[1])
    early=rt if ra<=sa else st
    return runs(rt,st,later)>=R and (abs(ra-sa)<=G or sum(x<later for x in early)>=E)
res=[]
for src,R,G,E in itertools.product(("clu","piv"),(2,3,4),(40,60,80,100,120,200),(1,2,3,99)):
    res.append((np.mean([rule(p,src,R,G,E)==p[0] for p in P]),src,R,G,E))
res.sort(reverse=True); print(res[:8])
# errors of the exp 147 rule
E=[p for p in P if rule(p,"clu",3,80,2)!=p[0]]
print("errors",len(E), collections.Counter((p[0],p[3]) for p in E).most_common(10))
for nm,fn in (("pattern width at start w0",lambda p:p[4]),("min strength",lambda p:min(p[1][3],p[2][3])),("min bounces",lambda p:min(p[1][4],p[2][4]))):
    a=[fn(p) for p in P if p[0]]; b=[fn(p) for p in P if not p[0]]
    print(f"{nm:28s} reported median {np.median(a):.1f} not {np.median(b):.1f}")
print("--- by kind: rule accuracy, and w0 / w1 / w1/w0 medians for reported vs not")
for kd in (4,5,6,7,8,9,10,11):
    Q=[p for p in P if p[3]==kd]
    if not Q: continue
    acc=np.mean([rule(p,"piv",3,80,2)==p[0] for p in Q])
    a=[p for p in Q if p[0]]; b=[p for p in Q if not p[0]]
    f=lambda L,fn:np.median([fn(p) for p in L]) if L else float("nan")
    print(kd,"n",len(Q),"reported %.2f"%np.mean([p[0] for p in Q]),"rule acc %.3f"%acc,"w0 %.0f/%.0f w1 %.0f/%.0f ratio %.2f/%.2f"%(f(a,lambda p:p[4]),f(b,lambda p:p[4]),f(a,lambda p:p[5]),f(b,lambda p:p[5]),f(a,lambda p:p[5]/p[4]),f(b,lambda p:p[5]/p[4])))
Q=[p for p in P if p[3] in (4,5,8)]
for t in (-50,-20,0,10,20,40):
    print("kinds 4/5/8 extra condition w1 >",t,"%.4f"%np.mean([(rule(p,"piv",3,80,2) and p[5]>t)==p[0] for p in Q]), "overall %.4f"%np.mean([((rule(p,"piv",3,80,2) and (p[5]>t or p[3] not in (4,5,8))))==p[0] for p in P]))
print("--- w1 > t for all kinds")
for src in ("clu","piv"):
    for t in (-10,-5,0,2,5):
        print(src,t,"%.4f"%np.mean([(rule(p,src,3,80,2) and p[5]>t)==p[0] for p in P]))
