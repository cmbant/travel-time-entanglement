#!/usr/bin/env python3
"""Checks for Section `sec:critical` of the W1 paper (smooth critical chains).

Exact-symbolic part (sympy):
  S1  frozen cut block G^0 = (a(1-w^2))^{-1}[[w,-w^2],[-w^2,w]] inverts the Schur
      matrix [[a/w,a],[a,a/w]], m_* = w/a solves a^2 m^2-(b-z)m+1=0, and at w=e^{iq}
      det(Im G^0) = 1/(4a^2)                                  (eq:frozendensity)
  S2  J^T m J = adj(m) for symmetric 2x2 m                     (Gram step, thm:lwsmooth)
  S3  int_A^B int_A^B (x+y)^{-2} = log((A+B)^2/(4AB))           (thm:lwsmooth(i))
  S4  one-step Q-form identity of lem:noturn
  S5  (1/pi) int (2cosh pi w)^{-2} dw = 1/(2 pi^2) and
      (1/(2pi^2)) int_0^1 h_1/(t(1-t)) dt = 1/6               (thm:lwsmooth constants)
Finite-matrix part (floating point; numerical evidence / illustration only):
  F1  cut Loewner identity of lem:loewner on a random Jacobi matrix
  F2  Pruefer-angle identity sum u_n^2 = a_N(u_N u'_{N+1}-u_{N+1}u'_N)
  F3  cut local law: ||G_c - G^0|| * L*eta stays bounded (lem:locallaw)
  F4  near-block Zolotarev bound of lem:blocks
  F5  variance slopes vs 1/(2 pi^2) for a no-turning-point chain and a trap chain
  F6  mandatory negative regression rem:remote: K remote pairs add exactly K/4,
      leave the kernel near the cut unchanged, give eigenvalue 1/2 of multiplicity
      K > 2 (impossible for any nearest-neighbour Fermi projection with a gap).
"""
import numpy as np
import scipy.linalg as sl
import sympy as sp

ok = True


def check(name, cond, info=""):
    global ok
    ok &= bool(cond)
    print(("PASS " if cond else "FAIL ") + name + (" : " + info if info else ""))


# ---------------- exact symbolic ----------------
a, q, b, z, w = sp.symbols('a q b z w')
G0 = sp.Matrix([[w, -w**2], [-w**2, w]]) / (a * (1 - w**2))
S0 = sp.Matrix([[a / w, a], [a, a / w]])
check("S1a G0*S0 = I", sp.simplify(G0 * S0 - sp.eye(2)) == sp.zeros(2, 2))
fp = (a**2 * (w / a)**2 - a * (w + 1 / w) * (w / a) + 1)
check("S1b m*=w/a fixed point", sp.simplify(fp) == 0)
ap, qp = sp.symbols('a q', positive=True)
Gq = G0.subs({w: sp.exp(sp.I * qp), a: ap})
ImG = (Gq - Gq.conjugate()) / (2 * sp.I)
ImG = ImG.applyfunc(lambda e: sp.simplify(sp.expand_complex(e)))
target = sp.Matrix([[1, -sp.cos(qp)], [-sp.cos(qp), 1]]) / (2 * ap * sp.sin(qp))
check("S1c Im G0(E+i0) closed form", (ImG - target).applyfunc(sp.simplify) == sp.zeros(2, 2))
check("S1d det Im G0 = 1/(4a^2)", sp.simplify(ImG.det() - 1 / (4 * ap**2)) == 0)
al, be, ga = sp.symbols('alpha beta gamma')
m = sp.Matrix([[al, be], [be, ga]])
J = sp.Matrix([[0, 1], [-1, 0]])
check("S2 J^T m J = adj m", sp.expand(J.T * m * J - m.adjugate()) == sp.zeros(2, 2))
A, Bv, x, y = sp.symbols('A B x y', positive=True)
I2 = sp.integrate(sp.integrate(1 / (x + y)**2, (y, A, Bv)), (x, A, Bv))
check("S3 shell integral", sp.simplify(sp.expand_log(I2 - sp.log((A + Bv)**2 / (4 * A * Bv)), force=True)) == 0)
u0, u1, u2, am, an = sp.symbols('u0 u1 u2 am an')
cn = sp.Symbol('c')
# recursion: 2 c u1 = u2 + (am/an) u0 ; Q(x,y) = x^2+y^2-2 c x y
u2s = 2 * cn * u1 - am / an * u0
Q = lambda X, Y: X**2 + Y**2 - 2 * cn * X * Y
lhs = Q(u1, u2s) - Q(u0, u1)
rhs = (1 - am / an) * (u0 * u2s - u0**2)
check("S4 Q-form one-step identity", sp.simplify(lhs - rhs) == 0)
om = sp.Symbol('omega', real=True)
c1 = sp.integrate(1 / (2 * sp.cosh(sp.pi * om))**2, (om, -sp.oo, sp.oo)) / sp.pi
check("S5a moment p=1 constant", sp.simplify(c1 - 1 / (2 * sp.pi**2)) == 0, str(sp.simplify(c1)))
t = sp.Symbol('t', positive=True)
h1 = -t * sp.log(t) - (1 - t) * sp.log(1 - t)
val = sp.Integral(h1 / (t * (1 - t)), (t, 0, 1)).evalf(30)
check("S5b entropy integral = pi^2/3", abs(val - sp.pi**2 / 3) < 1e-25, str(val))

# ---------------- finite matrices ----------------
rng = np.random.default_rng(1)


def chain(L, kind):
    N = 2 * L
    s = np.arange(1, N + 1) / L
    if kind == 'bulk':      # no turning point at the Fermi level
        av = 1 + 0.3 * np.sin(1.3 * s); bv = 0.4 * np.cos(2.1 * s); mu = 0.1
    else:                   # trap: turning points away from the cut
        av = np.ones(N); bv = 3.0 * (s - 1.0)**2; mu = 1.0
    return av[:-1], bv, mu, N


def cut_data(av, bv, mu, n0):
    E, U = sl.eigh_tridiagonal(bv, av)
    return E, U, U[[n0 - 1, n0], :]          # sites n0, n0+1 (1-based)


def variance_spectral(av, E, V, mu, n0):
    occ = E <= mu
    num = (np.outer(V[0, ~occ], V[1, occ]) - np.outer(V[1, ~occ], V[0, occ]))**2
    den = (E[~occ][:, None] - E[occ][None, :])**2
    return av[n0 - 1]**2 * np.sum(num / den)


# F1 Loewner identity on a random Jacobi matrix
N = 60; av = rng.uniform(0.5, 1.5, N - 1); bv = rng.normal(size=N); n0 = 25
E, U = sl.eigh_tridiagonal(bv, av); mu = np.median(E)
W = np.diag((np.arange(1, N + 1) <= n0).astype(float))
occ = E <= mu
Bdirect = U[:, ~occ].T @ W @ U[:, occ]
Vc = U[[n0 - 1, n0], :]
Bform = av[n0 - 1] * (np.outer(Vc[0, ~occ], Vc[1, occ]) - np.outer(Vc[1, ~occ], Vc[0, occ])) \
    / (E[occ][None, :] - E[~occ][:, None])
check("F1 Loewner identity", np.max(np.abs(Bdirect - Bform)) < 1e-10)
P = U[:, occ] @ U[:, occ].T
C = (W @ P @ W)[:n0, :n0]
lam = np.linalg.eigvalsh(C)
check("F1b Tr C(1-C) = ||B||_2^2", abs(np.sum(lam * (1 - lam)) - np.sum(Bform**2)) < 1e-10)

# F2 Pruefer identity (finite differences in E)
def dirichlet(Eval, av, bv):
    Nn = len(bv); ae = np.concatenate([av, [av[-1]]]); u = np.zeros(Nn + 2); u[1] = 1.0
    for n in range(1, Nn + 1):
        am1 = ae[n - 2] if n >= 2 else 0.0
        u[n + 1] = ((Eval - bv[n - 1]) * u[n] - am1 * u[n - 1]) / ae[n - 1]
    return u, ae[-1]
Ev, h = 0.123, 1e-6
u, aN = dirichlet(Ev, av, bv); up, _ = dirichlet(Ev + h, av, bv); um, _ = dirichlet(Ev - h, av, bv)
du = (up - um) / (2 * h)
lhs = np.sum(u[1:N + 1]**2); rhs = aN * (u[N] * du[N + 1] - u[N + 1] * du[N])
check("F2 Pruefer/CD identity", abs(lhs - rhs) / lhs < 1e-6, f"{lhs:.6e} vs {rhs:.6e}")

# F3 local law and F4 near block, on the bulk chain
for L in [400, 1600]:
    av, bv, mu, N = chain(L, 'bulk'); n0 = L
    E, U, V = cut_data(av, bv, mu, n0)
    a0, b0 = av[n0 - 1], bv[n0 - 1]
    for eta in [L**-0.5, L**-0.7]:
        zz = mu + 1j * eta
        Gc = (V * (1 / (E - zz))) @ V.T
        wv = np.roots([1, -(b0 - zz) / a0, 1]); wv = wv[np.argmin(abs(wv))]
        G0n = np.array([[wv, -wv**2], [-wv**2, wv]]) / (a0 * (1 - wv**2))
        err = np.linalg.norm(Gc - G0n, 2)
        check(f"F3 local law L={L} eta=L^{np.log(eta)/np.log(L):.1f}", err * L * eta < 5.0,
              f"||Gc-G0||={err:.3e}, times L*eta={err*L*eta:.3f}")
    eta1, tau = L**-0.6, L**-1.4
    occ = E <= mu
    sel_o = occ & (E >= mu - eta1) & (E <= mu - tau); sel_u = (~occ) & (E <= mu + eta1) & (E >= mu + tau)
    Bn = a0 * (np.outer(V[0, sel_u], V[1, sel_o]) - np.outer(V[1, sel_u], V[0, sel_o])) \
        / (E[sel_o][None, :] - E[sel_u][:, None])
    gam = (eta1 + tau)**2 / (4 * eta1 * tau)
    bound = 8 * (1 + np.log(16 * gam) / (2 * np.pi**2))
    check(f"F4 near-block Zolotarev bound L={L}", np.sum(Bn**2) <= bound, f"{np.sum(Bn**2):.3f} <= {bound:.3f}")

# F5 variance slopes (numerical evidence)
for kind in ['bulk', 'trap']:
    vals = []
    Ls = [200, 400, 800, 1600]
    for L in Ls:
        av, bv, mu, N = chain(L, kind); E, U, V = cut_data(av, bv, mu, L)
        vals.append(variance_spectral(av, E, V, mu, L))
    slopes = np.diff(vals) / np.log(2)
    print(f"     {kind}: V_L = {np.round(vals, 5)}, dyadic slopes {np.round(slopes, 4)}; 1/(2pi^2)={1/(2*np.pi**2):.4f}")
    check(f"F5 {kind} last slope within 10% of 1/(2pi^2)", abs(slopes[-1] * 2 * np.pi**2 - 1) < 0.1)

# F6 negative regression: remote pairs
L = 300; K = 6
av, bv, mu, N = chain(L, 'bulk'); n0 = L
av0, bv0 = av[K:N - K - 1], bv[K:N - K]
E0, U0 = sl.eigh_tridiagonal(bv0, av0)
P0 = U0[:, E0 <= mu] @ U0[:, E0 <= mu].T
Pp = np.zeros((N, N)); Pp[K:N - K, K:N - K] = P0
for r in range(K):
    psi = np.zeros(N); psi[r] = psi[N - 1 - r] = 1 / np.sqrt(2); Pp += np.outer(psi, psi)
check("F6a P' is a projection", np.max(np.abs(Pp @ Pp - Pp)) < 1e-10)
Cp = Pp[:n0, :n0]; C0m = P0[:n0 - K, :n0 - K]
lp = np.linalg.eigvalsh(Cp); l0 = np.linalg.eigvalsh(C0m)
dV = np.sum(lp * (1 - lp)) - np.sum(l0 * (1 - l0))
check("F6b variance shift = K/4", abs(dV - K / 4) < 1e-10, f"{dV:.12f}")
win = slice(n0 - 30, n0 + 30)
check("F6c kernel near the cut unchanged", np.max(np.abs(Pp[win, win] - P0[n0 - 30 - K:n0 + 30 - K, n0 - 30 - K:n0 + 30 - K])) == 0)
mult = int(np.sum(abs(lp - 0.5) < 1e-9))
mult_nn = int(np.sum(abs(l0 - 0.5) < 1e-9))
check("F6d eigenvalue 1/2 multiplicity K > 2 (NN bound is 2)", mult == K and mult_nn <= 2, f"{mult}, NN chain: {mult_nn}")
# multiplicity <= 2 of every singular value for the NN chain itself
s = np.sort(l0 * (1 - l0))[::-1]; s = s[s > 1e-4]
check("F6e NN chain: no singular value of multiplicity 3", np.all(s[:-2] - s[2:] > 1e-12))

print("ALL PASS" if ok else "SOME CHECKS FAILED")
raise SystemExit(0 if ok else 1)
