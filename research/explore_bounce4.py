import numpy as np
exec(open("explore_bounce1.py").read().split("res=[]")[0])
def count_exc(g,tol,R,gap=0,abs_=True):
    a=np.abs(g) if abs_ else g
    n=0; state=0; lastb=-999  # state 0 = away (armed), 1 = in touch
    for k,v in enumerate(a):
        if v<=tol:
            if state==0 and k-lastb>gap: n+=1
            state=1; lastb=k
        elif v>=R: state=0
    return n
res=[]
for tol in (6,7,8,9,10,12):
    for R in (tol+1,tol+4,12,15,20,25,30,40):
        if R<=tol: continue
        for gap in (0,3,5,8):
            for ab in (True,False):
                res.append((np.mean([count_exc(d["g"],tol,R,gap,ab)==d["b"] for d in D]),tol,R,gap,ab))
for r in sorted(res,reverse=True)[:12]: print(r)
