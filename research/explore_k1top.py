import numpy as np
from hz_common import windows, pxw
R=[]
for w in windows():
    for p in w["patterns"]:
        if p["kind"]!=1: continue
        y=p["y1"]+0.5; O,C,H,L=(pxw(w[k],w) for k in ("open","close","high","low")); top=np.minimum(O,C); bot=np.maximum(O,C)
        inside=(H<=y+0.5)&(L>=y-0.5)
        R.append((p["strength"],w.get("ticker","?"),p["y1"],int(((L>=y)&(H<=y)).sum()),int(((top<=y+4)&(bot>=y-4)).sum()),int((np.abs(C-y)<=3).sum()),int((L>=y-1).sum() if False else ((H<=y)&(L>=y)).sum()),
                  round(float(np.mean(np.abs(C-y))),1), int((np.minimum(np.abs(top-y),np.abs(bot-y))<=3).sum())))
R.sort(reverse=True)
print("strength ticker y1 | bars body within 4px band | closes within 3px | mean|close-y| | body edge within 3px")
for r in R[:15]: print(f"  {r[0]:12.0f} {r[1]:6s} {r[2]:3d} | {r[4]:3d} | {r[5]:3d} | {r[7]:6.1f} | {r[8]:3d}")
print("...")
for r in R[-8:]: print(f"  {r[0]:12.0f} {r[1]:6s} {r[2]:3d} | {r[4]:3d} | {r[5]:3d} | {r[7]:6.1f} | {r[8]:3d}")
a=np.array([(np.log(r[0]),r[4],r[5],r[7],r[8]) for r in R])
for k,nm in enumerate(["body band","closes 3px","mean|close-y|","edges 3px"]): print(nm, np.corrcoef(a[:,0],a[:,k+1])[0,1].round(3), np.corrcoef(a[:,0],np.log1p(a[:,k+1]))[0,1].round(3))
