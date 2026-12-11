"""Features of a Finviz line computed from its own geometry (x = bar*600/199)."""
import numpy as np
X = np.arange(200)*600/199
def px(v, w):
    """Exp 247: float32 like Finviz."""
    f = np.float32; M, m = f(w["patternsMaxRange"]), f(w["patternsMinRange"])
    return ((M - np.asarray(v, dtype=f)) * f(300) / (M - m)).astype(float)
def line_y(p, x=X): return p["y1"] + (p["y2"]-p["y1"])*(x - p["x1"])/(p["x2"]-p["x1"])
def features(w, p):
    o,c,h,l = (px(w[k], w) for k in ("open","close","high","low"))
    res = p["kind"]==2
    body = np.minimum(o,c) if res else np.maximum(o,c)   # pixel: resistance = top = min y
    ext = h if res else l
    ly = line_y(p)
    i0 = int(np.searchsorted(X, p["x1"]-1e-9))
    sgc = ((c - ly) if res else (ly - c))[i0:]    # >0 intact side
    sgb = ((body - ly) if res else (ly - body))[i0:]
    sge = ((ext - ly) if res else (ly - ext))[i0:]
    L = 600 - p["x1"]; dy = p["y2"]-p["y1"]; Lb = 200 - i0
    f = dict(L=L, Lb=Lb, dy=dy, absdy=abs(dy), slope=dy/L, ang=np.degrees(np.arctan2(-dy, L)) * (1 if res else -1),
             eucl=np.hypot(L,dy), bounces=p["bounces"], status=p["status"], res=int(res),
             end_gap=sgc[-1], area_c=np.clip(sgc,0,None).sum(), mean_c=sgc.mean(), med_c=np.median(sgc),
             mean_abs_c=np.abs(sgc).mean(), area_b=np.clip(sgb,0,None).sum(),
             n_c3=(np.abs(sgc)<=3).sum(), n_b3=(np.abs(sgb)<=3).sum(), n_e3=(np.abs(sge)<=3).sum(), n_b6=(np.abs(sgb)<=6).sum(),
             over_c=(-sgc).max(), n_cross=(sgc<-3).sum(), max_dev=sgc.max(),
             rng_px=(c.max()-c.min()), y1=p["y1"], y2=p["y2"], x1=p["x1"],
             vol=np.std(np.diff(c)), vol_seg=np.std(np.diff(c[i0:])) if Lb>2 else 0,
             price=w["close"][-1], dollar_range=w["patternsMaxRange"]-w["patternsMinRange"],
             horiz=int(dy==0))
    return f
