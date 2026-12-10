import numpy as np, itertools
exec(open("explore_bounce1.py").read().split("res=[]")[0])
def cnt_conf(g,tol,gap,N,R):
    hit=np.flatnonzero(np.abs(g)<=tol); cl=[]; last=-999
    for b in hit:
        if b-last>gap: cl.append([b])
        else: cl[-1].append(b)
        last=b
    n=0
    for k,c in enumerate(cl):
        if k==0: n+=1; continue
        after=g[c[-1]+1:c[-1]+1+N]
        if len(after) and after.max()>=R: n+=1
    return n
res=[]
for tol,N,R in itertools.product((8,9),(3,5,8,12,20,200),(8,10,12,15,20,30)):
    res.append((np.mean([cnt_conf(d["g"],tol,8,N,R)==d["b"] for d in D]),tol,N,R))
for r in sorted(res,reverse=True)[:10]: print(f"  {r[0]:.3f} tol {r[1]} confirm: moves >= {r[3]} px away within {r[2]} bars")
