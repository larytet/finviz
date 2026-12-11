import numpy as np, collections, itertools
exec(open("explore_bhyst.py").read().split("def hyst")[0])
D=collections.Counter()
for x in L:
    pr=len(gaps_for(x[2][:197],x[1],7,8)); D[(x[0],pr-x[0])]+=1
print("true bounces, pred-true: count")
for k in sorted(D): print(k,D[k])
def hybrid(g,i,T,M,E,skip):
    reps=gaps_for(g[:200-skip],i,T,M)
    if not reps: return 0
    out=[reps[0]]
    for r in reps[1:]:
        if g[out[-1]:r+1].max()>=E: out.append(r)
    return len(out)
res={}
for T,M,E,skip in itertools.product((6,7,8,9),(3,5,8),(0,10,15,20,25,30),(2,3)):
    res[(T,M,E,skip)]=np.mean([hybrid(x[2],x[1],T,M,E,skip)==x[0] for x in L])
for k,v in sorted(res.items(),key=lambda kv:-kv[1])[:10]: print(k,"%.3f"%v)
