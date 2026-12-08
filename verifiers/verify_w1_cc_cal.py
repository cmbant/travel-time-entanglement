#!/usr/bin/env python3
"""Numerical evidence for the calibration statements of notes/continuum_cut.tex (model half-line identity, model bounds, corner L^2 zone,
finite-N L^2(J_r) calibration).  Nothing here is a proof; it tests statements proved in the note.
Notation: F_x(rho) = e^{-i rho} M(1/2+ix, 1, 2i rho) (real), (rho F')' + (rho + 2x) F = 0, F(0) = 1; nu(e) = 1/(1+e^e); A(x) = sqrt(1+e^{-2 pi x});
S(u) = sin u/(pi u); F_x = int_{-1}^{1} e^{i rho xi} m(xi) dxi, m = cosh(pi x)/pi (1+xi)^{-1/2+ix} (1-xi)^{-1/2-ix}.
  [1] half-line identity int_0^inf S(rho-rho') F_x(rho') drho' = nu(2 pi x) F_x(rho) and int_{-inf}^0 ... = (1-nu) F_x(rho), for every rho, from the
      Abel-regularised Fourier form  (1/2pi) int m(xi) e^{i xi rho} [pi +- (Si + Si - i (Ci - Ci))] dxi  (computed in the rapidity xi = tanh(u/2));
      the closed Cauchy transform int m/(xi - z) = -(z^2-1)^{-1/2} exp(i x log((z+1)/(z-1))); the Fourier form of F_x against the ODE.
  [2] model bounds on x in [-10, 10]: (a) sup_{rho>=16(1+|x|)} sqrt(rho)|F|, sqrt(rho)|F'| <= 0.61, 0.63 A;  (b) int_{16(1+|x|)}^{32(1+|x|)} F^2 in [1/16, 0.26] A^2;
      (c) sup_{R>=2} int_0^R F^2 / (A^2 log(2+R)) (stated bound 10);  (d) |int_{rho+R}^inf S(rho-rho') F(rho') drho'| <= (4/(3 pi)) A R^{-1/2}, rho >= 16(1+|x|).
  [3] corner inner zone, quartic well (machinery of verify_w1_cc_corner.py [3]): int_0^R u^2 / (A^2 log(2+m+R)) and
      int_0^R (u-F)^2 / (hbar^2 (m^{20/3} + R^4) A^2 log(2+m+R)), m = 1+|x|, R in {4m, 40m}, hbar = 1e-7, 1e-8.
  [4] finite-N calibration, V = x^2/2 + x^4/4 (x0 = 0.3 b) and V = x^2/2 + 0.6 x^3 + x^4/4 (x0 = 0.5 a), E_F ~ 2, hbar in {0.04, 0.02, 0.01, 0.005} (N = 37..370):
      eigenfunctions psi_r of the block operator T_A (as in verify_w1_ct_cut.py), lam_r = <psi_r, C_A psi_r>, J_r = {y : k(x0-y) in [16(1+|x_r|), 32(1+|x_r|)]}.
"""
import os as _os_pin
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    _os_pin.environ[_v] = "1"  # BLAS thread count changes rounding-level output
import time
import numpy as np
from numpy.polynomial.legendre import leggauss, legvander
from scipy.integrate import solve_ivp, quad, cumulative_trapezoid
from scipy.linalg import eigh
from scipy.optimize import brentq
from scipy.special import sici

T0 = time.time()
ok_all = True
gl20, gw20 = leggauss(20)
gl32, gw32 = leggauss(32)


def check(name, ok, detail=""):
    global ok_all
    ok_all &= bool(ok)
    print(f"  {'PASS' if ok else 'FAIL'}  {name}  {detail}")


def nu(e):
    e = np.asarray(e, float)
    return np.where(e >= 0, np.exp(-np.abs(e)) / (1 + np.exp(-np.abs(e))), 1 / (1 + np.exp(-np.abs(e))))


def Aof(x):
    return float(np.sqrt(1 + np.exp(-2 * np.pi * x)))


def panels(a, b, w, gl=gl20, gw=gw20):
    """composite Gauss-Legendre nodes and weights on [a, b], panels of width <= w"""
    ed = np.linspace(a, b, max(1, int(np.ceil((b - a) / w))) + 1)
    md, hw = 0.5 * (ed[:-1] + ed[1:]), 0.5 * (ed[1:] - ed[:-1])
    return (md[:, None] + hw[:, None] * gl[None, :]).ravel(), (hw[:, None] * gw[None, :]).ravel()


def model(x, rhos):
    """Cauchy data (F, F') of the model ODE at the increasing points rhos (series start at 1e-8), as in verify_w1_cc_corner.py."""
    r0 = 1e-8
    a = [1.0, -2 * x]
    for k in range(1, 4):
        a.append(-(a[k - 1] + 2 * x * a[k]) / (k + 1) ** 2)
    F0 = sum(a[k] * r0 ** k for k in range(5)); Fp0 = sum(k * a[k] * r0 ** (k - 1) for k in range(1, 5))
    rhs = lambda r, y: [y[1], -(y[1] / r + (1 + 2 * x / r) * y[0])]
    sol = solve_ivp(rhs, [r0, rhos[-1]], [F0, Fp0], t_eval=rhos, rtol=1e-12, atol=1e-25, method='DOP853')
    assert sol.success
    return sol.y


def model_dense(x, rmax):
    """dense solution y = (F, F', I = int_0^rho F^2) of the model ODE on [1e-8, rmax]"""
    r0 = 1e-8
    a = [1.0, -2 * x]
    for k in range(1, 4):
        a.append(-(a[k - 1] + 2 * x * a[k]) / (k + 1) ** 2)
    F0 = sum(a[k] * r0 ** k for k in range(5)); Fp0 = sum(k * a[k] * r0 ** (k - 1) for k in range(1, 5))
    rhs = lambda r, y: [y[1], -(y[1] / r + (1 + 2 * x / r) * y[0]), y[0] * y[0]]
    sol = solve_ivp(rhs, [r0, rmax], [F0, Fp0, r0], rtol=1e-12, atol=1e-25, method='DOP853', dense_output=True)
    assert sol.success
    return sol.sol


# ---------------------------------------------------------------- band-limited representation in the rapidity xi = tanh(u/2)
U_u, W_u = panels(-80.0, 80.0, 1.0)
XI = np.tanh(U_u / 2)
OMXI = 2 / (1 + np.exp(U_u))          # 1 - xi
OPXI = 2 / (1 + np.exp(-U_u))         # 1 + xi


def mweights(x):
    """weights w_j with  int_{-1}^1 m(xi) g(xi) dxi = sum_j w_j g(xi_j)   (m dxi = cosh(pi x)/pi e^{i x u}/(2 cosh(u/2)) du)"""
    return W_u * (np.cosh(np.pi * x) / np.pi) * np.exp(1j * x * U_u) / (2 * np.cosh(U_u / 2))


def Ffour(x, rho):
    return np.sum(mweights(x) * np.exp(1j * rho * XI))


def Spm_four(x, rho, sign):
    """Abel-regularised Fourier form of the half-line integrals: int_0^inf S(rho-rho') F(rho') drho' (sign=+1), int_{-inf}^0 (sign=-1), equal to
    (1/2pi) int m e^{i xi rho} [pi + sign (Si(rho(1-xi)) + Si(rho(1+xi)) - i (Ci(|rho|(1-xi)) - Ci(|rho|(1+xi))))] dxi
    (from int_0^inf e^{-i rho'(eta-xi) - eps rho'} drho' = 1/(eps + i(eta-xi)), the principal value of e^{i tau rho}/tau on (-1-xi, 1-xi) and the delta at tau = 0)"""
    si = sici(rho * OMXI)[0] + sici(rho * OPXI)[0]
    dci = -U_u if rho == 0 else sici(abs(rho) * OMXI)[1] - sici(abs(rho) * OPXI)[1]      # log((1-xi)/(1+xi)) = -u at rho = 0
    return np.sum(mweights(x) * np.exp(1j * rho * XI) * (np.pi + sign * (si - 1j * dci))) / (2 * np.pi)


print("[1] half-line identity  S_+ F_x = nu(2 pi x) F_x,  S_- F_x = (1-nu) F_x,  and the Fourier / Cauchy forms")
XS1, RH1 = [-3, -1.5, -0.4, 0, 0.7, 2], [0, 0.5, 3, 20, -7]
eF = eP = eM = eIm = 0.0
for x in XS1:
    A = Aof(x)
    ref = model(x, np.array([0.5, 3.0, 20.0]))[0]
    for r, Fode in zip((0.5, 3.0, 20.0), ref):
        eF = max(eF, abs(Ffour(x, r) - Fode) / A)
    for rho in RH1:
        Frho = float(np.real(Ffour(x, rho)))
        sp, sm = Spm_four(x, rho, +1), Spm_four(x, rho, -1)
        eIm = max(eIm, abs(sp.imag) / A, abs(sm.imag) / A)
        eP = max(eP, abs(sp.real - float(nu(2 * np.pi * x)) * Frho) / A)
        eM = max(eM, abs(sm.real - (1 - float(nu(2 * np.pi * x))) * Frho) / A)
print(f"  x in {XS1}, rho in {RH1}:   max|F_four - F_ODE|/A = {eF:.1e}   max|S_+F - nu F|/A = {eP:.1e}   max|S_-F - (1-nu)F|/A = {eM:.1e}   max|Im|/A = {eIm:.1e}")
check("Fourier form of F_x agrees with the ODE solution", eF < 1e-9, f"({eF:.1e} < 1e-9 A)")
check("(S_+ F_x)(rho) = nu(2 pi x) F_x(rho)", eP < 1e-9, f"({eP:.1e} < 1e-9 A)")
check("(S_- F_x)(rho) = (1 - nu(2 pi x)) F_x(rho)", eM < 1e-9 and eIm < 1e-9, f"({eM:.1e} < 1e-9 A)")
eC = 0.0
for x in (-1.5, 0.0, 0.7, 2.0):
    for z in (0.3 + 0.5j, -2 + 0.1j, 1.5 + 0j, 0.2 - 0.7j, 3j, -0.9 - 0.05j):
        lhs = np.sum(mweights(x) / (XI - z))
        rhs = -(1 / z) * (1 - 1 / z ** 2) ** (-0.5) * np.exp(1j * x * np.log((z + 1) / (z - 1)))
        eC = max(eC, abs(lhs - rhs) / (np.cosh(np.pi * x) / np.pi))
check("closed-form Cauchy transform of m", eC < 1e-9, f"max |int m/(xi-z) + (z^2-1)^(-1/2) e^(ix log((z+1)/(z-1)))| / (cosh(pi x)/pi) = {eC:.1e}  (principal branches, z off [-1,1])")

# ---------------------------------------------------------------- [2] model bounds
print("[2] model bounds on x in [-10, 10]")
XS2 = list(np.linspace(-10, 10, 21)) + [-0.5, 0.5, -0.1, 0.1, 0.25, 1.5, 3.5, -7.5]
TAIL_X = {-8.0: 0, -3.0: 0, -1.0: 0, 0.0: 0, 1.0: 0, 3.0: 0, 8.0: 0}
Rs_tail = (50.0, 200.0, 800.0)
a_F = a_Fp = 0.0; b_lo, b_hi = 9.0, 0.0; c_max = 0.0; d_max = 0.0; d_arg = None; c_arg = None
for x in sorted(XS2):
    A = Aof(x); r_lo, r_hi = 16 * (1 + abs(x)), 32 * (1 + abs(x))
    rmax = max(600.0, 40 * (1 + abs(x)))
    istail = any(abs(x - t) < 1e-12 for t in TAIL_X)
    if istail:
        rmax = r_lo + 4 + max(Rs_tail) + 20
    sol = model_dense(x, rmax)
    rr = np.arange(r_lo, rmax, 0.05)
    Y = sol(rr)
    a_F = max(a_F, np.max(np.sqrt(rr) * abs(Y[0])) / A); a_Fp = max(a_Fp, np.max(np.sqrt(rr) * abs(Y[1])) / A)
    Ib = (sol(r_hi)[2] - sol(r_lo)[2]) / A ** 2
    b_lo, b_hi = min(b_lo, Ib), max(b_hi, Ib)
    Rg = np.unique(np.concatenate([np.geomspace(2, rmax, 3000), np.linspace(2, rmax, 3000)]))
    cr = sol(Rg)[2] / (A ** 2 * np.log(2 + Rg))
    if cr.max() > c_max:
        c_max, c_arg = cr.max(), (x, Rg[np.argmax(cr)])
    if istail:
        for rho in (r_lo, r_lo + 3.7):
            for R in Rs_tail:
                pts, wts = panels(0.0, rho + R, 4.0)
                pts = np.maximum(pts, 1e-8)
                d = rho - pts
                trunc = np.sum(wts * np.sinc(d / np.pi) / np.pi * sol(pts)[0])
                exact = float(nu(2 * np.pi * x)) * sol(rho)[0]          # nu F, the identity of [1]
                tail = abs(exact - trunc) / A * np.sqrt(R) / (4 / (3 * np.pi))
                if tail > d_max:
                    d_max, d_arg = tail, (float(x), float(rho), R)
print(f"  {len(XS2)} values of x in [-10, 10]")
check("(a) sup sqrt(rho)|F|/A <= 0.61 and sup sqrt(rho)|F'|/A <= 0.63 on rho >= 16(1+|x|)", a_F <= 0.61 and a_Fp <= 0.63, f"max = {a_F:.4f}, {a_Fp:.4f}")
check("(b) int_{16(1+|x|)}^{32(1+|x|)} F^2 / A^2 in [1/16, 0.26]", b_lo >= 1 / 16 and b_hi <= 0.26, f"range = [{b_lo:.4f}, {b_hi:.4f}]")
check("(c) sup_{R>=2} int_0^R F^2 / (A^2 log(2+R)) <= 10", c_max <= 10, f"max = {c_max:.4f} at (x, R) = ({c_arg[0]:.2f}, {c_arg[1]:.1f})")
check("(d) tail |int_{rho+R}^inf S F| / ((4/(3 pi)) A R^(-1/2)) <= 1", d_max <= 1, f"max ratio = {d_max:.4f} at (x, rho, R) = ({d_arg[0]:g}, {d_arg[1]:g}, {d_arg[2]:g})   (x in {sorted(TAIL_X)}, rho in {{16(1+|x|), +3.7}}, R in {Rs_tail})")

# ---------------------------------------------------------------- the quartic well (corner machinery of verify_w1_cc_corner.py)
EF, x0 = 2.0, 0.55
V = lambda x: x ** 2 / 2 + x ** 4 / 4
Vp = lambda x: x + x ** 3
b = brentq(lambda x: V(x) - EF, 0, 5)
p = lambda x: np.sqrt(max(2 * (EF - V(x)), 0))


def tint(x):
    f = lambda u: b * np.sin(u) / np.sqrt(2 * (EF - V(-b * np.cos(u))))
    return quad(f, 0, np.arccos(-x / b), epsabs=1e-13, epsrel=1e-13, limit=200)[0]


om = np.pi / tint(b); tc = tint(x0); p0 = p(x0)
G0 = np.cos(om * tc); g1 = om * np.sin(om * tc) / p0
Gpp0 = (-om * np.sin(om * tc) / p0 * Vp(x0) - om ** 2 * G0) / p0 ** 2


def regular(hb, x, rho_grid):
    """regular solution psi_x(x0 - s), psi(x0) = 1, on the grid of rho~ = k r(s); returns (rho~, u)"""
    k = p0 / hb; eps = 2 * hb * p0 * g1 * x

    def rhs(s, y):
        psi, w, t, g, lr = y; xx = x0 - s; pp2 = 2 * (EF - V(xx))
        Gp = -om * np.sin(om * t) / np.sqrt(pp2); Gpp = (Gp * Vp(xx) - om ** 2 * (G0 + g)) / pp2
        return [w / g, -(Gpp / 2 + (g * pp2 + eps) / hb ** 2) * psi, -1 / np.sqrt(pp2), -Gp, g1 / g]

    s0 = 1e-6 / k; b1 = -(eps / hb ** 2 + Gpp0 / 2) / g1
    y0 = [1 + b1 * s0, g1 * s0 * b1, tc - s0 / p0, g1 * s0 + Gpp0 / 2 * s0 ** 2, np.log(s0)]
    sg = np.asarray(rho_grid) / k
    sol = solve_ivp(rhs, [s0, sg[-1] * 1.0001], y0, t_eval=sg, rtol=1e-12, atol=1e-25, method='DOP853')
    assert sol.success
    return k * np.exp(sol.y[4]), sol.y[0]


print("[3] corner inner zone, quartic well: L^2 mass of the regular solution u and of u - F_x, rho~ in [0, R], R in {4m, 40m}, m = 1 + |x|")
rat1, rat2, scal = {}, {}, []
for x in (-6, -3, -1, 0, 2, 5):
    m = 1 + abs(x); A2 = 1 + np.exp(-2 * np.pi * x); Rm = 40 * m
    for hb in (1e-7, 1e-8):
        grid = np.concatenate([np.geomspace(2e-6, 1, 200)[:-1], np.linspace(1, Rm, int(200 * Rm))])
        rt, u = regular(hb, x, grid)
        F = model(x, rt)[0]
        cu = cumulative_trapezoid(u ** 2, rt, initial=0) + rt[0]; cd = cumulative_trapezoid((u - F) ** 2, rt, initial=0)
        for tag, R in (("rho_*", 4 * m), ("40m", Rm)):
            lg = np.log(2 + m + R)
            rat1[x, hb, tag] = np.interp(R, rt, cu) / (A2 * lg)
            rat2[x, hb, tag] = np.interp(R, rt, cd) / (hb ** 2 * (m ** (20 / 3) + R ** 4) * A2 * lg)
    scal.append(rat2[x, 1e-8, "40m"] / rat2[x, 1e-7, "40m"])
    print(f"  x={x:+d}  int u^2/(A^2 log): " + "  ".join(f"[R={t}, hb={h:.0e}] {rat1[x, h, t]:.4f}" for t in ("rho_*", "40m") for h in (1e-7, 1e-8))
          + "   int (u-F)^2/(hb^2 (m^(20/3)+R^4) A^2 log): " + "  ".join(f"{rat2[x, h, t]:.2e}" for t in ("rho_*", "40m") for h in (1e-7, 1e-8)))
r1, r2 = max(rat1.values()), max(rat2.values())
check("int_0^R u^2 / (A^2 log(2+m+R)) <= 10 (the model constant of [2c])", r1 <= 10, f"max = {r1:.4f}")
check("int_0^R (u-F)^2 / (hb^2 (m^(20/3)+R^4) A^2 log(2+m+R)) <= 0.9 (= 0.3^2 x 10, the corner Cauchy-error constant squared times [2c])", r2 <= 0.9, f"max = {r2:.3e}")
check("the same ratio is independent of hbar (scales as hb^2)", all(0.8 < s < 1.25 for s in scal), "ratio(hb=1e-8)/ratio(hb=1e-7), R = 40m: " + " ".join(f"{s:.3f}" for s in scal))


# ---------------------------------------------------------------- [4] finite-N calibration (Legendre-Galerkin block of verify_w1_ct_cut.py, semiclassical scaling)
def herm(M, x, s):
    """rows k<M: sqrt(s) h_k(s x) (scaled recurrence, no under/overflow)"""
    x = np.asarray(x, float) * s
    P = np.zeros((M, len(x))); ls = np.zeros(len(x))
    pm = np.full(len(x), np.pi ** -0.25); pc = np.sqrt(2) * x * pm; base = -x * x / 2
    P[0] = pm * np.exp(base); P[1] = pc * np.exp(base)
    for n in range(2, M):
        pn = np.sqrt(2 / n) * x * pc - np.sqrt((n - 1) / n) * pm
        pm, pc = pc, pn
        big = np.abs(pc) > 1e100
        if big.any():
            f = np.where(big, 1e-100, 1.0); pm, pc = pm * f, pc * f
            ls = ls + np.where(big, 100 * np.log(10), 0.0)
        P[n] = pc * np.exp(base + ls)
    return P * np.sqrt(s)


def eigsys_semi(coef, hb):
    s = 1.3 * hb ** -0.5
    M = int(1.8 * (int(2.6 / hb) + 15)) + 120
    a = np.sqrt((np.arange(M + 5) + 1.0) / 2.0)
    J = (np.diag(a, 1) + np.diag(a, -1)) / s
    Xp = [np.eye(M + 6), J]
    for _ in range(2, len(coef)):
        Xp.append(Xp[-1] @ J)
    Vm = sum(c * Xp[j][:M, :M] for j, c in enumerate(coef))
    k = np.arange(M)
    H = hb ** 2 * (np.diag(0.5 * s * s * (2 * k + 1)) - 0.5 * s ** 4 * Xp[2][:M, :M]) + Vm
    w, v = eigh(0.5 * (H + H.T))
    N = int(np.sum(w < EF))
    return w, v, M, s, N, 0.5 * (w[N - 1] + w[N])


def turning(coef, E):
    Vq = np.polynomial.polynomial.Polynomial(coef)
    xs = np.linspace(-20, 20, 40001); f = Vq(xs) - E; i0 = int(np.argmin(Vq(xs)))
    j = i0
    while f[j] < 0:
        j += 1
    bb = brentq(lambda x: Vq(x) - E, xs[j - 1], xs[j]); j = i0
    while f[j] < 0:
        j -= 1
    return brentq(lambda x: Vq(x) - E, xs[j], xs[j + 1]), bb


def tfun_vec(coef, E, a, bb, xs, nq=120):
    """travel time inside (a, bb), imaginary travel time outside; returns (region, value)"""
    Vq = np.polynomial.polynomial.Polynomial(coef)
    gl, gw = leggauss(nq); xm, hl = (a + bb) / 2, (bb - a) / 2
    xs = np.asarray(xs, float); reg = np.zeros(len(xs), int); tv = np.zeros(len(xs))
    ins = (xs > a) & (xs < bb)
    if ins.any():
        th0 = np.arccos(np.clip(-(xs[ins] - xm) / hl, -1, 1))
        xg = xm - hl * np.cos(0.5 * th0[:, None] * (gl[None, :] + 1))
        q = (E - Vq(xg)) / ((xg - a) * (bb - xg))
        tv[ins] = 0.5 * th0 * (np.reciprocal(np.sqrt(2 * q)) @ gw)
    u = 0.5 * (gl + 1)
    for mask, sgn, edge in ((xs <= a, -1, a), (xs >= bb, 1, bb)):
        if mask.any():
            d = np.abs(xs[mask] - edge); reg[mask] = sgn
            xg = edge + sgn * d[:, None] * u[None, :] ** 2
            tv[mask] = 0.5 * (2 * d[:, None] * u[None, :] / np.sqrt(np.maximum(1e-30, 2 * (Vq(xg) - E)))) @ gw
    return reg, tv


def solve_block(coef, frac, hb, nb, x_win=5.0):
    """eigenpairs of T_A on (a - pad, x0) and the data of the occupied space"""
    Vq = np.polynomial.polynomial.Polynomial(coef)
    w_all, v_all, M, s, N, E = eigsys_semi(coef, hb)
    a, bb = turning(coef, E); x0_ = frac * bb if frac > 0 else -frac * a
    gl_, gw_ = np.polynomial.chebyshev.chebgauss(300)
    xg = (a + bb) / 2 + (bb - a) / 2 * gl_
    T = np.sum(gw_ / np.sqrt(2 * (E - Vq(xg)) / ((xg - a) * (bb - xg))))
    tcut = tfun_vec(coef, E, a, bb, [x0_], nq=200)[1][0] / T; p2 = 2 * (E - Vq(x0_))
    om_, thc = np.pi / T, np.pi * tcut; p0_ = np.sqrt(p2); k = p0_ / hb
    LF = 4 * p2 * T * np.sin(thc) / (np.pi * hb); Om = 2 * hb * om_ * np.sin(thc); g1_ = om_ * np.sin(thc) / p0_
    pad = max(1.1, 14 * hb ** (2 / 3)); xl, xr = a - pad, x0_
    gl, gw = leggauss(3 * nb); xs = 0.5 * (xl + xr) + 0.5 * (xr - xl) * gl; wts = 0.5 * (xr - xl) * gw
    reg, tv = tfun_vec(coef, E, a, bb, xs)
    pl = np.sqrt(np.maximum(1e-30, np.abs(2 * (E - Vq(xs)))))
    G = np.where(reg == 0, np.cos(om_ * tv), -reg * np.cosh(om_ * tv)); Gp = np.where(reg == 0, -om_ * np.sin(om_ * tv) / pl, -om_ * np.sinh(om_ * tv) / pl)
    g = G - np.cos(thc)
    nrm = np.sqrt((2 * np.arange(nb) + 1) / (xr - xl)); P = legvander(gl, nb - 1); dP = np.zeros_like(P)
    dP[:, 1:] = np.arange(1, nb) * (P[:, :-1] - gl[:, None] * P[:, 1:]) / (1 - gl[:, None] ** 2)
    Vd, dV = P * nrm, dP * nrm * 2 / (xr - xl)
    Tm = hb ** 2 * ((dV.T * (wts * g)) @ dV + 0.5 * ((dV.T * (wts * Gp)) @ Vd + (Vd.T * (wts * Gp)) @ dV)) + 2 * (Vd.T * (wts * (Vq(xs) - E) * g)) @ Vd
    Tm += 0.5 * hb ** 2 * g1_ * np.outer(nrm, nrm)
    ev, U = eigh(0.5 * (Tm + Tm.T)); sel = np.where(np.abs(ev / Om) <= x_win)[0]
    phi = v_all[:, :N].T @ herm(M, xs, s)
    ov = (phi * wts) @ (Vd @ U[:, sel])
    return dict(hb=hb, N=N, a=a, x0=x0_, k=k, LF=LF, xl=xl, xr=xr, nrm=nrm, nb=nb, U=U[:, sel], x=ev[sel] / Om, lam=np.sum(ov ** 2, axis=0),
                px0=nrm @ U[:, sel], ov=ov, vocc=v_all[:, :N], M=M, s=s)


def modes_at(R, ys, r):
    t = np.clip(2 * (ys - 0.5 * (R['xl'] + R['xr'])) / (R['xr'] - R['xl']), -1 + 1e-15, 1 - 1e-15)
    return (legvander(t, R['nb'] - 1) * R['nrm']) @ R['U'][:, r]


print("[4] finite-N calibration: psi_r eigenfunctions of T_A, J_r = {k(x0-y) in [16 m_r, 32 m_r]}, m_r = 1 + |x_r|, window |x_r| <= 4 and J_r inside 0.75 k (x0-a)")
WELLS = {'quartic': ([0, 0, 0.5, 0, 0.25], 0.3), 'asym': ([0, 0, 0.5, 0.6, 0.25], -0.5)}
GRID = ((0.04, 280), (0.02, 450), (0.01, 700), (0.005, 1100))
OUT = {}
for well, (coef, frac) in WELLS.items():
    for hb, nb in GRID:
        R = solve_block(coef, frac, hb, nb)
        win = np.abs(R['x']) <= 4
        idx = np.where(win & (32 * (1 + np.abs(R['x'])) <= 0.75 * R['k'] * (R['x0'] - R['a'])))[0]
        band, cut, errc = [], [], []
        for r in idx:
            mr = 1 + abs(R['x'][r]); k = R['k']
            pts, wts = panels(R['x0'] - 32 * mr / k, R['x0'] - 16 * mr / k, (16 * mr / k) / max(4, int(8 * mr)), gl32, gw32)
            psi = modes_at(R, pts, r); mass = np.sum(wts * psi ** 2)
            CAp = (herm(R['M'], pts, R['s']).T @ R['vocc']) @ R['ov'][:, r]
            band.append(mass * np.log(R['LF'])); cut.append(R['px0'][r] ** 2 / k)
            errc.append(abs(np.sum(wts * psi * CAp) / mass - float(nu(2 * np.pi * R['x'][r]))))
        el = np.abs(R['lam'][win] - nu(2 * np.pi * R['x'][win]))
        OUT[well, hb] = dict(N=R['N'], n=len(idx), nwin=int(win.sum()), band=np.array(band), cut=np.array(cut), errc=np.array(errc), errb=el.max(), logLF=np.log(R['LF']),
                             xr=(R['x'][idx].min(), R['x'][idx].max()))
        D = OUT[well, hb]
        print(f"  {well:7s} hb={hb:5.3f} N={D['N']:3d} log LF={D['logLF']:.2f}  all levels |x|<=4: {D['nwin']}, J_r resolved for {D['n']} in [{D['xr'][0]:+.2f}, {D['xr'][1]:+.2f}]:"
              f"  (b) max|lam-nu| = {D['errb']:.2e}  (a) ||psi||^2_J log(LF) in [{D['band'].min():.3f}, {D['band'].max():.3f}]  psi(x0)^2/k in [{D['cut'].min():.1e}, {D['cut'].max():.1e}]"
              f"  (c) max|<1_J psi, C_A psi>/||psi||^2_J - nu| = {D['errc'].max():.2e}")
hbs = [h for h, _ in GRID]
check("(a) ||psi_r||^2_{L^2(J_r)} log(LF) in [0.3, 1.5] on every resolved window (all hbar, both wells; the whole window |x_r| <= 4 is resolved for hb <= 0.01)",
      all(OUT[w, h]['n'] >= 1 and OUT[w, h]['band'].min() >= 0.3 and OUT[w, h]['band'].max() <= 1.5 for w in WELLS for h in hbs) and all(OUT[w, h]['n'] == OUT[w, h]['nwin'] for w in WELLS for h in hbs[2:]),
      "min/max = " + ", ".join(f"{OUT[w, h]['band'].min():.2f}/{OUT[w, h]['band'].max():.2f}" for w in WELLS for h in hbs[2:]) + " (hb = 0.01, 0.005)")
check("(a') psi_r(x0)^2/k varies by > 1e8 over the window at hb = 0.005 while the band above is O(1)",
      all(OUT[w, 0.005]['cut'].max() / OUT[w, 0.005]['cut'].min() > 1e8 for w in WELLS),
      "spread = " + ", ".join(f"{OUT[w, 0.005]['cut'].max() / OUT[w, 0.005]['cut'].min():.1e}" for w in WELLS))
check("(b) max_{|x_r|<=4} |lam_r - nu(2 pi x_r)| decreases with hbar (strictly) and is < 1e-3 at hb = 0.005",
      all(all(OUT[w, hbs[i + 1]]['errb'] < OUT[w, hbs[i]]['errb'] for i in range(3)) and OUT[w, 0.005]['errb'] < 1e-3 for w in WELLS),
      "; ".join(f"{w}: " + " > ".join(f"{OUT[w, h]['errb']:.1e}" for h in hbs) for w in WELLS))
check("(c) L^2(J_r) calibration error decreases with hbar (strictly) and is < 1e-3 at hb = 0.005; within 10x the point-at-level error of (b) at hb = 0.005",
      all(all(OUT[w, hbs[i + 1]]['errc'].max() < OUT[w, hbs[i]]['errc'].max() for i in range(3)) and OUT[w, 0.005]['errc'].max() < 1e-3
          and OUT[w, 0.005]['errc'].max() < 10 * OUT[w, 0.005]['errb'] for w in WELLS),
      "; ".join(f"{w}: " + " > ".join(f"{OUT[w, h]['errc'].max():.1e}" for h in hbs) for w in WELLS))
print(f"\n{'ALL PASS' if ok_all else 'SOME FAILED'}   ({time.time() - T0:.0f} s)")
raise SystemExit(0 if ok_all else 1)
