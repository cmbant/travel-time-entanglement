#!/usr/bin/env python3
"""Numerical evidence for notes/continuum_cut.tex (the cut as a regular singular point).  N free fermions in H = -(1/2) d^2/dx^2 + V(x)
(hbar = 1), V = x^2/2 + x^4/4 and an asymmetric well, A = (-inf, x0), E_F the midgap.  T = g h + h g, g = G - G(x0), G = cos(omega t(x)).
T_A and T_{A^c} are computed by a Legendre-Galerkin method on [a-3, x0] and [x0, b+3] with the form
    <chi, T psi> = int g chi' psi' + (1/2) int g' (chi psi)' -+ (1/2) g'(x0) chi(x0) psi(x0) + 2 int (V-E_F) g chi psi
(the boundary term makes the form that of the differential expression with the regular boundary condition at x0).

  [1] Lemma cc-model (exact, checked with mpmath): F_x real, F_x(0) = 1, F_x = e^{-i rho} M(1/2+ix, 1, 2 i rho), the ODE (rho F')' + (rho+2x) F = 0,
      the bounds of (b), and (c): (1/2pi) int m (pi + i Lambda) = 1/(1+e^{2 pi x}); the Abel-regularised integral against its Fourier form.
  [2] (S1), numerical evidence: [Theta - G_0]/pi mod 1 is constant over the central levels (G_0 = x log(LF) - arg Gamma(1/2+ix)), for T_A and T_{A^c}.
  [3] numerical evidence for Remark cc-doublet and (S2): the levels of T_A and T_{A^c} coincide, lam_A + lam_{A^c} = 1,
      lam = psi_c(x0)^2/(psi(x0)^2 + psi_c(x0)^2), psi(x0)^2 Theta'/(2 pi k (1-nu)) -> 1, and the profile psi(x0 - rho/k)/psi(x0) = F_x(rho).
  [4] numerical evidence for Prop. cc-cal and Prop. cc-closure: lam = (P psi)(x0)/psi(x0), lam = nu(2 pi x), lam is an eigenvalue of C;
      Tr C(1-C) - sum over the window of lam(1-lam) is the tail of the lattice sum.
"""
import os as _os_pin
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    _os_pin.environ[_v] = "1"  # BLAS thread count changes rounding-level output
import time
import numpy as np
import mpmath as mp
from numpy.polynomial.legendre import leggauss, legvander
from scipy.linalg import eigh
from scipy.optimize import brentq

T0 = time.time()
ok_all = True
WELLS = {'quartic': [0, 0, 0.5, 0, 0.25], 'asym': [0, 0, 0.5, 0.6, 0.25]}


def check(name, cond):
    global ok_all
    ok_all &= bool(cond)
    print(f"  {'PASS' if cond else 'FAIL'}  {name}")


def nu(x):
    return 1.0 / (1.0 + np.exp(2 * np.pi * np.asarray(x, float)))


def argG(x):
    return float(mp.loggamma(mp.mpc(0.5, x)).imag)


def digam(x):
    return float(mp.digamma(mp.mpc(0.5, x)).real)


def Fx(x, rho):
    return float((mp.exp(-1j * rho) * mp.hyp1f1(mp.mpc(0.5, x), 1, 2j * rho)).real)


def herm(M, x, s):
    """rows k<M: sqrt(s) h_k(s x) (scaled recurrence, no under/overflow)."""
    x = np.asarray(x, float) * s
    P = np.zeros((M, len(x)))
    ls = np.zeros(len(x))
    pm = np.full(len(x), np.pi ** -0.25)
    pc = np.sqrt(2) * x * pm
    base = -x * x / 2
    P[0] = pm * np.exp(base)
    P[1] = pc * np.exp(base)
    for n in range(2, M):
        pn = np.sqrt(2 / n) * x * pc - np.sqrt((n - 1) / n) * pm
        pm, pc = pc, pn
        big = np.abs(pc) > 1e100
        if big.any():
            f = np.where(big, 1e-100, 1.0)
            pm, pc = pm * f, pc * f
            ls = ls + np.where(big, 100 * np.log(10), 0.0)
        P[n] = pc * np.exp(base + ls)
    return P * np.sqrt(s)


def eigsys(coef, nlev, s=2.0, hb=1.0):
    """lowest nlev eigenpairs of H = -(hb^2/2) d^2 + sum coef[j] x^j (j<=4) in the basis sqrt(s) h_k(s x), k<M."""
    M = 4 * nlev + 100
    a = np.sqrt((np.arange(M + 5) + 1) / 2.0)
    J = (np.diag(a, 1) + np.diag(a, -1)) / s
    Xp = [np.eye(M + 6), J]
    for _ in range(2, len(coef)):
        Xp.append(Xp[-1] @ J)
    V = sum(c * Xp[j][:M, :M] for j, c in enumerate(coef))
    k = np.arange(M)
    H = hb**2 * (np.diag(0.5 * s**2 * (2 * k + 1)) - 0.5 * s**4 * Xp[2][:M, :M]) + V
    w, v = np.linalg.eigh(0.5 * (H + H.T))
    return w[:nlev], v[:, :nlev], M, s


def turning(coef, E):
    V = np.polynomial.polynomial.Polynomial(coef)
    xs = np.linspace(-60, 60, 120001)
    f = V(xs) - E
    i0 = np.argmin(V(xs))
    j = i0
    while f[j] < 0:
        j += 1
    b = brentq(lambda x: V(x) - E, xs[j - 1], xs[j])
    j = i0
    while f[j] < 0:
        j -= 1
    a = brentq(lambda x: V(x) - E, xs[j], xs[j + 1])
    return a, b


def tfun(coef, EF, a, b, x, nq=200):
    """travel time t(x) = int_a^x dx/p inside; for x>b: s_b = int_b^x dx/|p|; for x<a: s_a = int_x^a dx/|p|; returns (region, value)."""
    V = np.polynomial.polynomial.Polynomial(coef)
    gl, gw = leggauss(nq)
    xm, hl = (a + b) / 2, (b - a) / 2
    if a < x < b:
        th0 = np.arccos(-(x - xm) / hl)
        xg = xm - hl * np.cos(th0 / 2 * (gl + 1))
        q = (EF - V(xg)) / ((xg - a) * (b - xg))
        return 0, th0 / 2 * np.sum(gw / np.sqrt(2 * q))
    u = (gl + 1) / 2
    if x >= b:
        xg = b + (x - b) * u**2
        return 1, 0.5 * np.sum(gw * 2 * (x - b) * u / np.sqrt(2 * (V(xg) - EF)))
    xg = a - (a - x) * u**2
    return -1, 0.5 * np.sum(gw * 2 * (a - x) * u / np.sqrt(2 * (V(xg) - EF)))


def classical(coef, EF, x0):
    a, b = turning(coef, EF)
    V = np.polynomial.polynomial.Polynomial(coef)
    th, w = np.polynomial.chebyshev.chebgauss(300)      # exact at the endpoints: T = int dtheta / sqrt(2 q)
    xg = (a + b) / 2 + (b - a) / 2 * th
    T = np.sum(w / np.sqrt(2 * (EF - V(xg)) / ((xg - a) * (b - xg))))
    _, tc = tfun(coef, EF, a, b, x0)
    return a, b, T, tc / T, 2 * (EF - V(x0))




def block(coef, N, frac, nb):
    """T_A and T_{A^c}: levels x = eps/Omega, occupations, values at the cut, row values, profiles."""
    Vp = np.polynomial.polynomial.Polynomial(coef)
    E, vec, M, s = eigsys(coef, 3 * N)
    EF = 0.5 * (E[N - 1] + E[N])
    a, b = turning(coef, EF)
    x0 = frac * b if frac > 0 else -frac * a
    a, b, T, tauc, p2 = classical(coef, EF, x0)
    om, thc = np.pi / T, np.pi * tauc
    p0 = np.sqrt(p2)
    LF, Om, g1 = 4 * p2 * T * np.sin(thc) / np.pi, 2 * om * np.sin(thc), om * np.sin(thc) / p0
    y0 = (vec.T @ herm(M, np.array([x0]), s))[:N, 0]
    out = dict(LF=LF, k=p0)
    for side in ('A', 'Ac'):
        xl, xr = (a - 3.0, x0) if side == 'A' else (x0, b + 3.0)
        nq = 3 * nb
        gl, gw = leggauss(nq)
        xs, w = (xl + xr) / 2 + (xr - xl) / 2 * gl, gw * (xr - xl) / 2
        G, Gp = np.zeros(nq), np.zeros(nq)
        for i, x in enumerate(xs):
            r, t = tfun(coef, EF, a, b, x)
            p = np.sqrt(abs(2 * (EF - Vp(x))))
            if r == 0:
                G[i], Gp[i] = np.cos(om * t), -om * np.sin(om * t) / p
            else:
                G[i], Gp[i] = -r * np.cosh(om * t), -om * np.sinh(om * t) / p
        g = G - np.cos(thc)
        nrm = np.sqrt((2 * np.arange(nb) + 1) / (xr - xl))
        P = legvander(gl, nb - 1)
        dP = np.zeros_like(P)
        dP[:, 1:] = np.arange(1, nb) * (P[:, :-1] - gl[:, None] * P[:, 1:]) / (1 - gl[:, None] ** 2)
        Vd, dV = P * nrm, dP * nrm * 2 / (xr - xl)
        Tm = (dV.T * (w * g)) @ dV + 0.5 * ((dV.T * (w * Gp)) @ Vd + (Vd.T * (w * Gp)) @ dV) + 2 * (Vd.T * (w * (Vp(xs) - EF) * g)) @ Vd
        bv = nrm * (1.0 if side == 'A' else (-1.0) ** np.arange(nb))      # basis values at x0
        Tm += (0.5 if side == 'A' else -0.5) * g1 * np.outer(bv, bv)       # g'(x0) = -g1
        ev, U = eigh(0.5 * (Tm + Tm.T))
        sel = np.where(np.abs(ev / Om) < 3.2)[0]
        phi = vec.T @ herm(M, xs, s)
        psi = Vd @ U[:, sel]
        ov = (phi[:N] * w) @ psi
        px0 = bv @ U[:, sel]
        res = dict(x=ev[sel] / Om, lam=np.sum(ov**2, axis=0), px0=px0, row=(y0 @ ov) / px0)
        if side == 'A':
            out['C'] = (phi[:N] * w) @ phi[:N].T
            rho = np.array([0.5, 1.0, 2.0, 3.0])
            Pr = legvander(2 * ((x0 - rho / p0) - (xl + xr) / 2) / (xr - xl), nb - 1) * nrm
            res['prof'] = (Pr @ U[:, sel]) / px0
            res['rho'] = rho
        out[side] = res
    return out


print("[1] Lemma cc-model")
mp.mp.dps = 25
e1 = e2 = e3 = e4 = e5 = 0.0
for x in (-1.3, -0.4, 0.0, 0.7, 1.6):
    al = mp.mpc(-0.5, x)
    m = lambda xi: mp.cosh(mp.pi * x) / mp.pi * (1 + xi) ** al * (1 - xi) ** mp.conj(al)
    F = lambda rho: mp.quad(lambda xi: mp.exp(1j * rho * xi) * m(xi), [-1, 0, 1])
    e1 = max(e1, abs(F(0) - 1))
    for rho in (0.3, 2.0, 9.0):
        K = mp.exp(-1j * rho) * mp.hyp1f1(mp.mpc(0.5, x), 1, 2j * rho)
        e2 = max(e2, abs(F(rho) - K), abs(K.imag))
        f = lambda r: (mp.exp(-1j * r) * mp.hyp1f1(mp.mpc(0.5, x), 1, 2j * r)).real
        e3 = max(e3, abs(rho * mp.diff(f, rho, 2) + mp.diff(f, rho) + (rho + 2 * x) * f(rho)))
    lim = mp.quad(lambda xi: m(xi) * (mp.pi + 1j * mp.log((1 + xi) / (1 - xi))), [-1, 0, 1]) / (2 * mp.pi)
    e4 = max(e4, abs(lim - 1 / (1 + mp.exp(2 * mp.pi * x))))
    eta = mp.mpf(1) / 4
    lhs = mp.quad(lambda r: mp.exp(-eta * r) * mp.sin(r) / (mp.pi * r) * f(r), mp.linspace(0, 60, 31))
    keta = lambda xi: -1j * (mp.log(eta - 1j * (xi - 1)) - mp.log(eta - 1j * (xi + 1)))
    e5 = max(e5, abs(lhs - mp.quad(lambda xi: m(xi) * keta(xi), [-1, 0, 1]) / (2 * mp.pi)))
print(f"  |F_x(0)-1| {float(e1):.1e}   |F_x - e^(-i rho) M|, |Im| {float(e2):.1e}   ODE residual {float(e3):.1e}")
print(f"  |(1/2pi) int m (pi + i Lambda) - nu(2 pi x)| {float(e4):.1e}   Abel integral (eta = 1/4) against its Fourier form {float(e5):.1e}")
check("Lemma cc-model (a) and (c)", max(e1, e2, e4) < 1e-12 and e3 < 1e-8 and e5 < 1e-6)
bmax = max(abs(Fx(x, r)) * np.sqrt(r) / ((1 + abs(x)) * np.cosh(np.pi * x)) for x in (-2, -0.5, 0, 0.5, 2) for r in np.geomspace(1, 300, 40))
print(f"  sup |F_x(rho)| sqrt(rho) / ((1+|x|) cosh(pi x)) over the grid = {bmax:.3f}")
check("Lemma cc-model (b): the bound holds on the grid with C_F = 1", bmax < 1.0)

RES = {}
for well, frac in (('quartic', 0.3), ('asym', -0.5)):
    for N, nb in ((40, 520), (80, 760)):
        RES[well, N] = block(WELLS[well], N, frac, nb)

print("[2] (S1): spread over the central levels |x| <= 1.3 of [x log(LF) - arg Gamma(1/2+ix)]/pi mod 1")
for (well, N), R in RES.items():
    sp = []
    for side in ('A', 'Ac'):
        x = R[side]['x']
        x = x[np.abs(x) < 1.3]
        q = np.array([(xx * np.log(R['LF']) - argG(xx)) / np.pi for xx in x])
        q = q - np.round(q - q[0])
        sp.append(q.max() - q.min())
    R['spread'] = max(sp)
    print(f"  {well:8s} N={N:3d}  log(LF) = {np.log(R['LF']):.3f}   spread A {sp[0]:.1e}   A^c {sp[1]:.1e}")
check("spread < 5e-3 at N = 80 and decreasing in N", all(RES[w, 80]['spread'] < 5e-3 and RES[w, 80]['spread'] < RES[w, 40]['spread'] for w in WELLS))

print("[3] doublets, the mass ratio, the normalisation and the profile at the cut (levels |x| <= 1.3)")
for (well, N), R in RES.items():
    A, B = R['A'], R['Ac']
    iA = np.where(np.abs(A['x']) < 1.3)[0]
    iB = np.array([np.argmin(np.abs(B['x'] - A['x'][i])) for i in iA])
    xa, la, pa = A['x'][iA], A['lam'][iA], A['px0'][iA] ** 2
    lb, pb = B['lam'][iB], B['px0'][iB] ** 2
    R['d_x'] = np.max(np.abs(xa - B['x'][iB]))
    R['d_sum'] = np.max(np.abs(la + lb - 1))
    R['d_mass'] = np.max(np.abs(la - pb / (pa + pb)))
    Thp = np.array([np.log(R['LF']) - digam(xx) for xx in xa])
    R['norm'] = pa * Thp / (2 * np.pi * R['k'] * (1 - nu(xa)))
    R['d_prof'] = max(abs(A['prof'][j, i] - Fx(A['x'][i], rr)) for i in iA for j, rr in enumerate(A['rho']))
    R['d_prof1'] = max(abs(A['prof'][j, i] - Fx(A['x'][i], rr)) for i in iA for j, rr in enumerate(A['rho']) if rr <= 1.0)
    R['iA'], R['xa'], R['la'] = iA, xa, la
    print(f"  {well:8s} N={N:3d}  |x_A - x_Ac| {R['d_x']:.1e}   |lam_A + lam_Ac - 1| {R['d_sum']:.1e}   |lam - mass ratio| {R['d_mass']:.1e}"
          f"   psi(x0)^2 Theta'/(2 pi k (1-nu)) in [{R['norm'].min():.3f}, {R['norm'].max():.3f}]   profile rho<=1: {R['d_prof1']:.1e}, rho<=3: {R['d_prof']:.1e}")
check("levels of T_A and T_{A^c} coincide to 1e-3, occupations complementary to 1e-5 (N = 80)", all(RES[w, 80]['d_x'] < 1e-3 and RES[w, 80]['d_sum'] < 1e-5 for w in WELLS))
check("lam = psi_c(x0)^2/(psi(x0)^2 + psi_c(x0)^2) to 3e-4 (N = 80)", all(RES[w, 80]['d_mass'] < 3e-4 for w in WELLS))
check("normalisation at the cut within 5% of the model value (N = 80)", all(np.all(np.abs(RES[w, 80]['norm'] - 1) < 0.05) for w in WELLS))
check("profile within 0.01 of F_x for rho <= 1 and within 0.12 for rho <= 3 (N = 80), decreasing in N",
      all(RES[w, 80]['d_prof1'] < 0.01 and RES[w, 80]['d_prof'] < 0.12 and RES[w, 80]['d_prof'] < RES[w, 40]['d_prof'] for w in WELLS))

print("[4] calibration from one row, and the closure by the variance")
GE = float(np.euler_gamma)
for (well, N), R in RES.items():
    A = R['A']
    iA, xa, la = R['iA'], R['xa'], R['la']
    lamC = np.linalg.eigvalsh(R['C'])
    R['d_row'] = np.max(np.abs(la - A['row'][iA]))
    R['d_cal'] = np.max(np.abs(la - nu(xa)))
    R['d_spec'] = max(np.min(np.abs(lamC - l)) for l in la)
    V = float(np.sum(lamC * (1 - lamC)))
    win = float(np.sum(A['lam'] * (1 - A['lam'])))
    xm = np.min(np.abs(A['x'])[np.argsort(np.abs(A['x']))][-2:])
    R['rest'] = V - win
    print(f"  {well:8s} N={N:3d}  |lam - (P psi)(x0)/psi(x0)| {R['d_row']:.1e}   |lam - nu(2 pi x)| {R['d_cal']:.1e}   dist(lam, spec C) {R['d_spec']:.1e}")
    print(f"           Tr C(1-C) = {V:.5f}   formula {(np.log(R['LF']) + 1 + GE) / (2 * np.pi**2):.5f}   window |x| < 3.2 ({len(A['x'])} levels): {win:.5f}"
          f"   rest {R['rest']:.1e}   (e^(-2 pi 2.6) log(LF)/pi = {np.exp(-2 * np.pi * 2.6) * np.log(R['LF']) / np.pi:.1e})")
check("lam = (P psi)(x0)/psi(x0) to 3e-4 and lam = nu(2 pi x) to 6e-4 (N = 80)", all(RES[w, 80]['d_row'] < 3e-4 and RES[w, 80]['d_cal'] < 6e-4 for w in WELLS))
check("each lam is an eigenvalue of C to 1e-5", all(R['d_spec'] < 1e-5 for R in RES.values()))
check("variance outside the window |x| < 3.2 is below 1e-5 in modulus", all(abs(R['rest']) < 1e-5 for R in RES.values()))
print(f"\n{'ALL PASS' if ok_all else 'SOME FAIL'}   ({time.time() - T0:.0f} s)")
