import json, os, numpy as np
B=os.path.expanduser("~/fvr/finviz_samples")
for t in ("ARCO","F","WMB","CNNE","IAI","SAH","RGTI","BCAT"):
    a=json.load(open(f"{B}/new_2026-12-10/daily_{t}_b1000.json")); b=json.load(open(f"{B}/new_2026-12-10b/daily_{t}_t2.json"))
    print(f"== {t}: t1 OHLCV {[a[k][-1] for k in ('open','high','low','close','volume')]}  t2 {[b[k][-1] for k in ('open','high','low','close','volume')]}")
    for pa in a["patterns"]:
        m=[pb for pb in b["patterns"] if pb["kind"]==pa["kind"] and (pb["x1"],pb["y1"],pb["x2"],pb["y2"],pb.get("x3"),pb.get("y3"))==(pa["x1"],pa["y1"],pa["x2"],pa["y2"],pa.get("x3"),pa.get("y3"))]
        print(f"   kind {pa['kind']:2d} x1={pa['x1']:3d} S t1={pa['strength']:11.3f} t2={m[0]['strength'] if m else None!s:>11}  ratio={m[0]['strength']/pa['strength'] if m else float('nan'):.5f}  b {pa['bounces']}->{m[0]['bounces'] if m else '-'}")
