import numpy as np
exec(open("explore_bounce1.py").read().split("res=[]")[0])
def cl_(g,tol=8,gap=8):
    hit=np.flatnonzero(np.abs(g)<=tol); cl=[]; last=-999
    for b in hit:
        if b-last>gap: cl.append([b])
        else: cl[-1].append(b)
        last=b
    return cl
def cnt(g,endk=None,len1t=None,tol=8):
    cl=cl_(g,tol); n=len(g); out=0
    for t,c in enumerate(cl):
        if endk is not None and t>0 and c[-1]>=n-1-endk: continue
        if len1t is not None and t>0 and len(c)==1 and abs(g[c[0]])>len1t: continue
        out+=1
    return out
print("base", np.mean([cnt(d["g"])==d["b"] for d in D]).round(3))
for k in (0,1,2,3,5):
    print("drop cluster reaching last bars k=",k, np.mean([cnt(d["g"],endk=k)==d["b"] for d in D]).round(3))
for t in (2,3,4,5,6):
    print("drop single-bar touches with |g|>",t, np.mean([cnt(d["g"],len1t=t)==d["b"] for d in D]).round(3))
