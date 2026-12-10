import numpy as np
exec(open("explore_bounce1.py").read().split("res=[]")[0])
for e in (0,1,2,3,5,8):
    for tol,gap in ((8,8),(9,8),(7,8)):
        print("drop last",e,"bars tol",tol,round(np.mean([count(d["g"][:len(d["g"])-e],tol,gap)==d["b"] for d in D]),3))
