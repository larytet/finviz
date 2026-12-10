import numpy as np, itertools
from load import load_windows
from feats import px, line_y, X
W = [w for w in load_windows() if w["patterns"]]
def st(v, lo, hi, far):
    return 2 if v>far else 1 if v>hi else 0 if v>=-lo else -1 if v>=-far else -2
best=[]
for xe, ser in itertools.product((597, 600), ("close","body")):
  for lo,hi,far in itertools.product((8,10,12),(10,12,14),(45,50,55)):
    ok=n=0
    for w in W:
        o,c = px(w["open"],w), px(w["close"],w)
        for p in w["patterns"]:
            if p["kind"] not in (2,3): continue
            ly=line_y(p, np.array([xe]))[0]
            v = c[-1] if ser=="close" else (min(o[-1],c[-1]) if p["kind"]==2 else max(o[-1],c[-1]))
            g = (v-ly) if p["kind"]==2 else (ly-v)
            ok += st(g,lo,hi,far)==p["status"]; n+=1
    best.append((ok/n, ok, n, xe, ser, lo, hi, far))
best.sort(reverse=True)
for b in best[:6]: print(b)
# kinds 1: status vs close
ok=n=0
for w in W:
    c=px(w["close"],w)
    for p in w["patterns"]:
        if p["kind"]==1:
            g=c[-1]-p["y1"]; n+=1; ok+= st(abs(g),10,12,50)==p["status"]
print("kind1 status with |gap| and same bands:", ok, n)
