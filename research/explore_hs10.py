import numpy as np
from hz_common import windows
from rules import X, pxw
for w in windows():
    for q in w["patterns"]:
        if q["kind"] in (16,17):
            Po,Pc=pxw(w["open"],w),pxw(w["close"],w)
            bars=[int(np.argmin(np.abs(X-q["x%d"%k]))) for k in (1,2,3,4)]
            print(w["ticker"],q["kind"],"S",q["strength"],"st",q["status"],"b",q["bounces"],[(q["x%d"%k],q["y%d"%k]) for k in (1,2,3,4)],"bars",bars)
