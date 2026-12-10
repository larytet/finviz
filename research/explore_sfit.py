import numpy as np
exec(open("explore_stol.py").read().split("for TOL in")[0])
A,ya=build(["1","2","3"],10,3); B,yb=build(["4"],10,3)
m=LinearRegression().fit(F(A,"log1p e"),ya); print("tol10 merge3 coefs: intercept %.3f"%m.intercept_, np.round(m.coef_,3).tolist(), "set4 %.3f"%m.score(F(B,"log1p e"),yb))
A2,y2=build(["1","2","3","4"],10,3); m2=LinearRegression().fit(F(A2,"log1p e"),y2); print("all sets: %.3f"%m2.intercept_, np.round(m2.coef_,3).tolist())
