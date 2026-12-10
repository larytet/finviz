"""Tangency test on many candidate series: a correct series should give overshoot<=1px and min gap<1px for most lines."""
import numpy as np
from scipy.signal import savgol_filter
from load import load_windows
W = [w for w in load_windows() if w["patterns"]]
def px(v, w): return (w["patternsMaxRange"] - np.asarray(v, float)) * 300.0 / (w["patternsMaxRange"] - w["patternsMinRange"])
def sma(v, n): v=np.asarray(v,float); out=np.convolve(v, np.ones(n)/n, mode="full")[:len(v)]; out[:n-1]=v[:n-1]; return out
def ema(v, n):
    v=np.asarray(v,float); a=2/(n+1); o=np.empty_like(v); o[0]=v[0]
    for i in range(1,len(v)): o[i]=a*v[i]+(1-a)*o[i-1]
    return o
def csma(v,n): return np.convolve(np.pad(np.asarray(v,float),(n//2,n//2),mode="edge"), np.ones(n)/n, mode="valid")
bars = np.arange(200)
def S(w, kind, name):
    o,h,l,c = (np.asarray(w[k],float) for k in ("open","high","low","close"))
    if name=="close": return c
    if name=="body": return np.maximum(o,c) if kind==2 else np.minimum(o,c)
    if name=="extreme": return h if kind==2 else l
    if name=="mid_body_extreme": return (np.maximum(o,c)+h)/2 if kind==2 else (np.minimum(o,c)+l)/2
    if name=="hlc3": return (h+l+c)/3
    if name.startswith("sma"): return sma(c,int(name[3:]))
    if name.startswith("csma"): return csma(c,int(name[4:]))
    if name.startswith("ema"): return ema(c,int(name[3:]))
    if name.startswith("sg"): n,p = name[2:].split("_"); return savgol_filter(c,int(n),int(p))
for name in ("close","body","extreme","mid_body_extreme","hlc3","sma2","sma3","csma3","csma5","ema2","ema3","sg5_2","sg7_2","sg9_3","sg11_3"):
    mins=[]; over=[]
    for w in W:
        for p in w["patterns"]:
            if p["kind"] not in (2,3): continue
            s = px(S(w,p["kind"],name), w)
            x = 3*bars + 1
            line = p["y1"] + (p["y2"]-p["y1"])*(x - p["x1"])/(p["x2"]-p["x1"])
            sg = (s - line) if p["kind"]==2 else (line - s)
            m = (x >= p["x1"]-1)
            mins.append(np.abs(sg[m]).min()); over.append(-sg[m].min())
    mins=np.array(mins); over=np.array(over)
    print(f"{name:18s} median min|gap| {np.median(mins):.2f}  share<1 {(mins<1).mean():.2f}  overshoot median {np.median(over):.2f} p90 {np.percentile(over,90):.1f}  share overshoot<=1 {(over<=1).mean():.2f}")
