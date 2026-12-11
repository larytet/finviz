import numpy as np, math, pickle, os
exec(open("explore_sunits.py").read().split('y=np.array([r[0] for r in rows])')[0])
y=np.array([r[0] for r in rows])
PHI=np.array([[f["n"],np.log(np.maximum(f["ex"],1)/f["tm"]).sum(),f["sld"],f["L"],f["sl"],math.log(max(f["tail"],1)),math.log(f["tm"])] for _,f in rows])
pickle.dump((PHI,y),open("/tmp/e2e_phi.pkl","wb"))
th=np.load("/tmp/theta_sel.npy"); reg=np.array([-2.371,1.0,0.5,-1.314,-1.438,0.305,-0.082])
for nm,t in (("regression theta",reg),("selection theta",th)):
    z=PHI@t; A=np.c_[np.ones(len(y)),z]; c,*_=np.linalg.lstsq(A,y,rcond=None); r=y-A@c
    print(nm,"R2 %.4f"%(1-r.var()/y.var()),"scale %.3f"%c[1])
