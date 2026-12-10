"""F: kind1 and horizontal support changed by the same ratio 0.97959. Which window-level quantity changed by that ratio (or a simple power of it)?"""
import json, os, numpy as np
B=os.path.expanduser("~/fvr/finviz_samples")
def q(d):
    o,h,l,c,v=(np.array(d[k][-200:],float) for k in ("open","high","low","close","volume"))
    tr=np.maximum(h[1:],c[:-1])-np.minimum(l[1:],c[:-1])
    return dict(sum_vol=v.sum(), mean_vol_excl_last=v[:-1].mean(), last_vol=v[-1], last_close=c[-1], std_close=c.std(), std_ret=np.std(np.diff(np.log(c))),
                atr14=tr[-14:].mean(), atr200=tr.mean(), mean_close=c.mean(), vwap=(c*v).sum()/v.sum(), last_rel_vol=v[-1]/v.mean())
for t in ("F","ARCO","WMB","CNNE","IAI","RGTI","BCAT"):
    a=json.load(open(f"{B}/new_2026-12-10/daily_{t}_b1000.json")); b=json.load(open(f"{B}/new_2026-12-10b/daily_{t}_t2.json"))
    k1a=[p["strength"] for p in a["patterns"] if p["kind"]==1]; k1b=[p["strength"] for p in b["patterns"] if p["kind"]==1]
    target=np.log(k1b[0]/k1a[0]) if k1a and k1b else np.nan
    qa,qb=q(a),q(b)
    out=[]
    for k in qa:
        r=np.log(qb[k]/qa[k]) if qa[k]>0 and qb[k]>0 else np.nan
        out.append((k, r, target/r if r and abs(r)>1e-9 else np.nan))
    print(f"== {t}: log kind1 ratio {target:+.5f}")
    for k,r,e in out: print(f"    {k:18s} log ratio {r:+.5f}   implied exponent {e:+.3f}")
