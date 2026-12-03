"""Drori's bounds U_N, B_N solved from their definition, against the open-domain envelope (B, U).

Normalization: x = 0, f(x) = 0, f'(x) = 0, L = 1, y = v = (1, 0), f'(y) = h.
U_N and B_N are the convex programs of Drori, J. Convex Anal. 27 (2020), Section 3.3 (consecutive pairs only),
solved directly with cvxpy.  U is the minimum of the dual function Phi of the paper, equation (6),
    Phi(lambda) = lambda.h + int_0^1 sigma((1-t)v - lambda) dt,   sigma(w) = w.v/2 + |w|/2,
and B = v.h - U.  The N^-2 table uses the finite dual Phi_N of Section 6 (minimized to machine precision);
it is checked against the cvxpy values first.  Needs numpy, scipy, cvxpy.
"""
from math import hypot, sqrt, asinh
import numpy as np
import cvxpy as cp
from scipy.integrate import quad
from scipy.optimize import minimize, brentq

V = np.array([1.0, 0.0])
R = 0.5


def drori(h, n, sense, degenerate=False):
    f = cp.Variable(n + 1)
    g = cp.Variable((n + 1, 2))
    cons = [f[0] == 0, g[0] == 0, g[n] == h]
    for i in range(n):
        d = g[i] - g[i + 1]
        cons.append(0.5 * cp.sum_squares(d) <= f[i] - f[i + 1] + (g[i + 1] @ V) / n)
        cons.append(0.5 * cp.sum_squares(d) <= f[i + 1] - f[i] - (g[i] @ V) / n)
    obj = cp.Maximize(f[n]) if sense > 0 else cp.Minimize(f[n])
    prob = cp.Problem(obj, cons)
    prob.solve(solver=cp.CLARABEL, tol_gap_abs=1e-9, tol_gap_rel=1e-9, tol_feas=1e-9)
    assert prob.status == "optimal" or (degenerate and prob.status == "optimal_inaccurate"), prob.status
    return float(f.value[n])


def sigma(w):
    return w[0] / 2 + R * hypot(w[0], w[1])


def envelope(h):
    def phi(lam):
        val = quad(lambda t: sigma(((1 - t) - lam[0], -lam[1])), 0, 1, epsabs=1e-14, epsrel=1e-14, limit=400)[0]
        return lam[0] * h[0] + lam[1] * h[1] + val
    best = None
    for start in ([0.5, -0.1], [0.5, 0.1], [0.2, -0.3], [0.8, -0.05]):
        r = minimize(phi, start, method="Nelder-Mead", options=dict(xatol=1e-13, fatol=1e-15, maxiter=40000))
        if best is None or r.fun < best.fun:
            best = r
    lam = best.x
    p0, p1 = np.array([1 - lam[0], -lam[1]]), np.array([-lam[0], -lam[1]])
    kappa = (R / 24) * (V @ (p0 / np.linalg.norm(p0) - p1 / np.linalg.norm(p1)))
    return best.fun, float(V @ h) - best.fun, kappa, lam


def finite_dual(h, n, lam0):
    """U_N as the minimum of Phi_N(lambda) = lambda.h + (1/n) sum_j max_{|z|<=R} [w_j.(v/2+z) + (R^2-|z|^2)/(2n)]."""
    tj = (np.arange(n) + 0.5) / n
    def phin(lam):
        w0, w1 = (1 - tj) - lam[0], -lam[1] + 0 * tj
        nw = np.hypot(w0, w1)
        big = nw >= R / n
        val = np.where(big, w0 / 2 + R * nw, w0 / 2 + n * nw ** 2 / 2 + R * R / (2 * n))
        return lam[0] * h[0] + lam[1] * h[1] + val.mean()
    r = minimize(phin, lam0, method="Nelder-Mead", options=dict(xatol=1e-14, fatol=1e-16, maxiter=40000))
    return r.fun


# 0. Exact arithmetic for the two-step example (Theorem 1.4): v = (1, 0), h = (1/2, 2/5), N = 2.
from fractions import Fraction as Fr
dot = lambda a, b: a[0] * b[0] + a[1] * b[1]
vv, hh = (Fr(1), Fr(0)), (Fr(1, 2), Fr(2, 5))
q0, q1 = (Fr(4, 5), Fr(2, 5)), (Fr(1, 5), Fr(2, 5))
assert dot(hh, hh) < dot(hh, vv)                                    # h is interior to D
assert all(dot(q, q) == dot(q, vv) for q in (q0, q1))               # q0, q1 on the boundary circle of D
assert tuple((a + b) / 2 for a, b in zip(q0, q1)) == hh             # mean velocity h
w = (q0[0] - hh[0], q0[1] - hh[1])
assert (3 * dot(hh, vv) - dot(hh, hh)) / 4 + (dot(w, vv) - dot(w, w)) / 4 == Fr(13, 40)   # U_2
assert dot((q0[0] - vv[0], q0[1] - vv[1]), q1) == Fr(3, 25)         # excess coefficient in Section 5
print("two-step example: q0=(4/5,2/5), q1=(1/5,2/5), U_2=13/40, excess 3/25 delta^2 (exact)")

# 1. The two-step example of the paper, h = (1/2, 2/5).
h = np.array([0.5, 0.4])
c = brentq(lambda x: x * asinh(0.5 / x) - 0.4, 0.01, 2, xtol=1e-15)
closed = 0.25 + hypot(0.5, c) / 4 - c / 5
U, B, kappa, lam = envelope(h)
assert abs(U - closed) < 1e-10, (U, closed)
assert abs(kappa - 1 / (48 * hypot(0.5, c))) < 1e-7
U = closed
B = float(V @ h) - U
# N = 1 is Drori's inequality (2): |h|^2/2 <= f(y) <= v.h - |h|^2/2.
assert abs(drori(h, 1, +1) - (h @ V - h @ h / 2)) < 1e-8 and abs(drori(h, 1, -1) - h @ h / 2) < 1e-8
assert abs(drori(h, 2, +1) - 13 / 40) < 1e-8
print(f"h=(1/2,2/5): c={c:.12f}, U={U:.12f} (closed form), B={B:.12f}, kappa={kappa:.10f} (closed form {1/(48*hypot(0.5, c)):.10f})")
print("  N    U_N (cvxpy)    B_N (cvxpy)    U_N (finite dual)  N^2(U-U_N)")
for n in (1, 2, 3, 4, 8, 16, 32, 64, 128, 256):
    ud = finite_dual(h, n, lam)
    if n <= 64:
        un, bn = drori(h, n, +1), drori(h, n, -1)
        assert B < bn - 1e-9 and bn <= un + 1e-9 and un < U - 1e-9
        assert abs((U - un) - (bn - B)) < 1e-7 and abs(un - ud) < 1e-7
        print(f"  {n:3d}  {un:.10f}  {bn:.10f}  {ud:.12f}     {n * n * (U - ud):.10f}")
    else:
        print(f"  {n:3d}  {'':12s}  {'':12s}  {ud:.12f}     {n * n * (U - ud):.10f}")
assert abs(256 ** 2 * (U - finite_dual(h, 256, lam)) - kappa) < 2e-6

# 2. Drori's Figure 3 setting: |y| = 1, |f'(y)|^2 = 1/2, <f'(y), y> = s in (1/2, sqrt(1/2)).
print("Figure 3 setting (|y|=1, |f'(y)|^2=1/2):")
print("  s     Thm3.2 low  B           B_50        B_5         B_2         U_2         U_5         U_50        U           Thm3.2 up")
for s in (0.52, 0.55, 0.6, 0.65, 0.7):
    h = np.array([s, sqrt(0.5 - s * s)])
    U, B, kappa, lam = envelope(h)
    vals = {n: (drori(h, n, -1), drori(h, n, +1)) for n in (2, 5, 50)}
    row = [s * s / 2, B, vals[50][0], vals[5][0], vals[2][0], vals[2][1], vals[5][1], vals[50][1], U, s - s * s / 2]
    assert row[0] <= B + 1e-9 and B < vals[50][0] < vals[5][0] <= vals[2][0]
    assert vals[2][1] <= vals[5][1] < vals[50][1] < U <= row[-1] + 1e-9
    print(f"  {s:.2f}  " + "  ".join(f"{x:.8f}" for x in row))
    # Table 2 prints U_50 from the finite dual Phi_50, an upper bound on U_50 by weak duality, and B_50 = s - U_50.
    ud = min(finite_dual(h, 50, x0) for x0 in (lam, np.array([0.5, -0.3]), np.array([0.5, 0.3]), np.array([0.0, 0.0])))
    assert ud <= vals[50][1] + 1e-9 and vals[50][1] - ud < 2e-6
    print(f"        N = 50 from the finite dual: B_50={s - ud:.8f}  U_50={ud:.8f}  (direct solver minus dual: {vals[50][1] - ud:.1e})")

# 3. Boundary and collinear ends of that range.
for s, label in ((0.5, "boundary h.v = |h|^2"), (sqrt(0.5), "collinear h = v/sqrt2")):
    h = np.array([s, sqrt(max(0.5 - s * s, 0.0))])
    un, bn = drori(h, 8, +1, True), drori(h, 8, -1, True)
    exact = (0.25, 0.25) if s == 0.5 else (0.25, sqrt(0.5) - 0.25)
    note = "no strictly feasible point" if s == 0.5 else "B_N = B and U_N = U"
    assert abs(bn - exact[0]) < 1e-5 and abs(un - exact[1]) < 1e-5
    print(f"  {label}: B_8={bn:.8f}  U_8={un:.8f}  (exact {exact[0]:.8f}, {exact[1]:.8f}; {note})")
print("all assertions passed")
