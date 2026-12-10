exec(open("explore_t2.py").read().split("for i in info")[0].replace("rows.append((np.log(pb[\"strength\"]/pa[\"strength\"]), {k:fb[k]-fa[k] for k in fa}, pa[\"kind\"], t))",
 "rows.append((np.log(pb['strength']/pa['strength']), {k:fb[k]-fa[k] for k in fa}, pa['kind'], t, pa, pb, fa, fb))"))
import collections
by=collections.defaultdict(list)
for r in rows: by[r[3]].append(r)
for t,R in list(by.items())[:12]:
    print("==",t)
    for y,d,k,_,pa,pb,fa,fb in R:
        print(f"  kind {k} x1 {pa['x1']:3d} y1 {pa['y1']:3d} y2 {pa['y2']:3d} b {pa['bounces']} S {pa['strength']:.4g} -> {pb['strength']:.4g} dlog {y:+.3f}  gc {fa['gc']:+.1f}->{fb['gc']:+.1f} gh {fa['gh']:+.1f}->{fb['gh']:+.1f} gl {fa['gl']:+.1f}->{fb['gl']:+.1f}")
