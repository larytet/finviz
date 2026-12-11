import math, numpy as np, collections
exec(open("explore_k1snap2.py").read().split("def run(")[0])
def run(T,rep):
    hits=0; offhit=0
    for y,sw,M,U,pp,last in W:
        votes=collections.defaultdict(list)
        for k,val in sw: votes[round(val/(U/2))].append((k,val))
        if not votes: continue
        lev=max(votes,key=lambda L:(len(votes[L]),-abs(L*U/2-last)))
        vs=votes[lev]; lp=lev*U/2
        r={"mean":np.mean([v for _,v in vs]),"median":np.median([v for _,v in vs]),"latest":max(vs)[1],"earliest":min(vs)[1],
           "closest":min(vs,key=lambda kv:abs(kv[1]-lp))[1],"farthest":max(vs,key=lambda kv:abs(kv[1]-lp))[1]}[rep]
        if abs(r-lp)*pp>T: row=math.floor((M-r)*pp+1e-9)
        else: row=math.floor((M-lp)*pp+1e-9)
        hits+=row==y
    return hits/len(W)
print("baseline %.4f"%run(1e9,"mean"))
for rep in ("mean","median","latest","earliest","closest","farthest"):
    print(rep,[("%.1f"%T,"%.4f"%run(T,rep)) for T in (6,7,8,9,9.5,10,11)])
