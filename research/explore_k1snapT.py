import numpy as np, math, collections
from hz_common import windows
from rules import nice_unit, half_grid_index, pxw, X
# For each kind 1 level and each flat kind 2/3 line: distance (px) from the nearest half-gridline row; on/off grid
on_d=[];off_d=[]; fl_on=[]; fl_off=[]
for w in windows():
    M,m=w["patternsMaxRange"],w["patternsMinRange"]; U=nice_unit(max(w["high"]),min(w["low"])); pp=(M-m)/300
    def info(y):
        p=M-(y+0.5)*pp; kh=round(p/(U/2)); yh=(M-kh*U/2)/pp; return math.floor(yh+1e-9)==y, abs(y+0.5-yh)
    for q in w["patterns"]:
        if q["kind"]==1:
            on,d=info(q["y1"])
            if not on: off_d.append(d)
        if q["kind"] in (2,3) and q["y1"]==q["y2"]:
            on,d=info(q["y1"])
            # raw body at the anchor
            i=int(np.flatnonzero(np.floor(X)==q["x1"])[0]); P={k:pxw(w[k],w) for k in ("open","close")}
            body=min(P["open"][i],P["close"][i]) if q["kind"]==2 else max(P["open"][i],P["close"][i])
            kh=round((M-body*pp)/(U/2)); yh=(M-kh*U/2)/pp
            (fl_on if on else fl_off).append((round(abs(body-yh),1),round(abs(body-q["y1"]-0.5),1)))
print("kind 1 off-grid distance from nearest half-gridline (px):",np.round(sorted(off_d),1).tolist())
print("flat lines on-grid: anchor body distance to its half-gridline, percentiles",np.percentile([a for a,b in fl_on],[50,90,99,100]))
print("flat lines off-grid (body->halfgrid, body->row):",sorted(fl_off))
