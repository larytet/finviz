import numpy as np
exec(open("explore_bounce1.py").read().split("res=[]")[0])
for t in (8,8.5,9,9.1,9.2,9.25,9.3,9.5,9.75,10,10.5,11):
    for gap in (8,):
        print(t,gap, round(np.mean([count(d["g"],t,gap)==d["b"] for d in D]),3))
