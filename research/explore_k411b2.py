import numpy as np, collections, math, itertools
from hz_common import windows, X, pxw
from rules import original_lines, gaps_for
data=[]
for w in windows():
    L={(p["x1"],p["y1"],p["x2"],p["y2"]):p for p in w["patterns"] if p["kind"] in (2,3)}
    O=original_lines(w); Po,Pc=pxw(w["open"],w),pxw(w["close"],w)
    for q in w["patterns"]:
        if not 4<=q["kind"]<=11: continue
        a=L.get((q["x1"],q["y1"],q["x2"],q["y2"])); b=L.get((q["x3"],q["y3"],q["x4"],q["y4"]))
        if not a or not b: continue
        R=[]
        for p in (a,b):
            i=int(np.flatnonzero(np.floor(X)==p["x1"])[0]); sg=1 if p["kind"]==2 else -1
            body=np.minimum(Po,Pc) if sg==1 else np.maximum(Po,Pc); x0,y0,sl=O[id(p)]; g=sg*(body-(y0+sl*(X-x0)))
            R.append((gaps_for(g,i),i,p["bounces"]))
        data.append((q["bounces"],R,q["kind"]))
print("B distribution:",sorted(collections.Counter(d[0] for d in data).items()))
C=collections.Counter()
for B,R,k in data:
    later=max(R[0][1],R[1][1])
    for gap,from_later in itertools.product((0,3,5,8,12,20),(False,True)):
        allr=sorted([r for reps,i,_ in R for r in reps if (not from_later or r>=later)])
        n=0; last=-999
        for r in allr:
            if r-last>gap: n+=1
            last=r
        C[(gap,from_later)]+= n==B
    C["min(3, ...)"]+=0
    C["max(3, ceil mean)"]+= max(3,math.ceil((R[0][2]+R[1][2])/2))==B
    C["max(3, max)"]+= max(3,max(R[0][2],R[1][2]))==B
    C["max(3, sum-2)"]+= max(3,R[0][2]+R[1][2]-2)==B
    C["max(3, sum-1)"]+= max(3,R[0][2]+R[1][2]-1)==B
n=len(data)
for k,v in sorted(C.items(),key=lambda t:-t[1])[:12]: print(f"  {str(k):28s} {v/n:.3f}")
T=collections.defaultdict(collections.Counter)
for B,R,k in data: T[(min(R[0][2],R[1][2]),max(R[0][2],R[1][2]))][B]+=1
for k in sorted(T): print("  components",k,"-> B",dict(sorted(T[k].items())))
C2=collections.Counter()
for B,R,k in data:
    (ra,ia,ba),(rb,ib,bb)=R
    if ia<=ib: E,Lt=(ra,ia,ba),(rb,ib,bb)
    else: E,Lt=(rb,ib,bb),(ra,ia,ba)
    for slack in (0,3,5,8):
        before=sum(r<Lt[1]-slack for r in E[0])
        C2[("b_later + b_earlier - earlier touches before later start-slack",slack)]+= Lt[2]+E[2]-before==B
        C2[("same, at least 3",slack)]+= max(3,Lt[2]+E[2]-before)==B
    C2["ours: later reps + earlier reps after later start"]+= len(Lt[0])+sum(r>=Lt[1] for r in E[0])==B
print()
for k,v in sorted(C2.items(),key=lambda t:-t[1]): print(f"  {str(k):80s} {v/len(data):.3f}")
C3=collections.Counter(); m=0
for B,R,k in data:
    (ra,ia,ba),(rb,ib,bb)=R
    if len(ra)!=ba or len(rb)!=bb: continue
    m+=1; later=max(ia,ib)
    seq=sorted([(r,0) for r in ra]+[(r,1) for r in rb])
    for from_later in (False,True):
        s=[t for t in seq if not from_later or t[0]>=later]
        runs=1+sum(1 for x,y in zip(s,s[1:]) if x[1]!=y[1]) if s else 0
        C3[("alternation runs",from_later)]+=runs==B
        C3[("runs, at least 3",from_later)]+=max(3,runs)==B
        C3[("count",from_later)]+=len(s)==B
    C3["max(3, ceil mean)"]+=max(3,math.ceil((ba+bb)/2))==B
print("\npatterns with both component counts reproduced:",m)
for k,v in sorted(C3.items(),key=lambda t:-t[1]): print(f"  {str(k):40s} {v/m:.3f}")
C4=collections.Counter(); bad=[]
for B,R,k in data:
    (ra,ia,ba),(rb,ib,bb)=R
    if len(ra)!=ba or len(rb)!=bb: continue
    later=max(ia,ib); seq=sorted([(r,0) for r in ra]+[(r,1) for r in rb])
    def runs(s): return 1+sum(1 for x,y in zip(s,s[1:]) if x[1]!=y[1]) if s else 0
    for back in (0,3,5,8,15):
        s=[t for t in seq if t[0]>=later-back]
        C4[("from later start - %d"%back,"min3")]+=max(3,runs(s))==B
    pre=[t for t in seq if t[0]<later]
    s=([pre[-1]] if pre else [])+[t for t in seq if t[0]>=later]
    C4[("from earlier line's last touch before later start","min3")]+=max(3,runs(s))==B
    C4[("from earlier line's last touch before later start","raw")]+=runs(s)==B
    if max(3,runs([t for t in seq if t[0]>=later]))!=B: bad.append((B,runs([t for t in seq if t[0]>=later]),k,[(t[0],"RS"[t[1]] if True else "") for t in seq],later))
for k,v in sorted(C4.items(),key=lambda t:-t[1]): print(f"  {str(k):70s} {v/268:.3f}")
for b in bad[:14]: print("  B",b[0],"runs",b[1],"kind",b[2],"later start",b[4],"touches",b[3])
print()
for K in (0,1,2,3,4,5,6,8,10,12):
    ok=0
    for B,R,k in data:
        (ra,ia,ba),(rb,ib,bb)=R
        if len(ra)!=ba or len(rb)!=bb: continue
        later=max(ia,ib); s=sorted([(r,0) for r in ra if r<200-K]+[(r,1) for r in rb if r<200-K]); s=[t for t in s if t[0]>=later]
        runs=1+sum(1 for x,y in zip(s,s[1:]) if x[1]!=y[1]) if s else 0
        ok+= max(3,runs)==B
    print(f"  ignore touches in last {K:2d} bars: {ok/268:.3f}")
