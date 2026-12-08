#!/usr/bin/env python3
"""Checks for Proposition ctent of notes/continuum_traps.tex: for H = -(hb^2/2) d^2 + V with V smooth, V -> infinity, E_F in a compact set of regular energies and x0
inside the well, Tr h(C) = <h>/(2 pi^2) log N + o(log N) for every h = H(lambda(1-lambda)) with H = o(sqrt x); in particular S = (1/6) log N + o(log N).
Wells and data as in verify_w1_continuum_lead.py (V = x^2/2 + x^4/4, x0 = 0.3 b; V = x^2/2 + 0.6 x^3 + x^4/4, x0 = 0.5 a; hb = I(2)/(pi N), N = 50..400).
  [1] slopes against log N (N = 100..400) of Tr C(1-C) and S: 1/(2 pi^2) and 1/6 = <h>/(2 pi^2); negative control: <h>/pi^2 (twice) rejected.
  [2] Tr[C(1-C)]^p - (B(p,p) log LF/(2 pi^2) + E_p), p = 2, 3, stays bounded (the higher moments carry oscillating corrections, so their slopes at these N are rough).
  [3] (numerical evidence for Conjecture ct:conj, not for the proposition) S - (log LF/6 + E_1) and S^(2) - (log LF/8 + E_2), LF of eq:ctLF, are small.
Numerical evidence only; the proposition is proved in the note (class P given Yafaev 2011)."""
import sys
import time
import numpy as np
from numpy.polynomial import Polynomial as Poly
from numpy.polynomial.legendre import leggauss
from numpy.polynomial.chebyshev import chebgauss
from scipy.optimize import brentq

T0 = time.time()
FAIL = []
WELLS = {'quartic': ([0, 0, 0.5, 0, 0.25], 0.3), 'asym': ([0, 0, 0.5, 0.6, 0.25], -0.5)}
GL, GW = leggauss(60)
CH, CW = chebgauss(60)
EPS = 0.3          # energy half-width of the window
EF0 = 2.0


def check(ok, msg):
    print(('PASS ' if ok else 'FAIL ') + msg, flush=True)
    if not ok:
        FAIL.append(msg)


def herm(M, x, s):
    """rows k<M: sqrt(s) h_k(s x) (normalised Hermite functions, scaled recurrence)"""
    x = np.asarray(x, float) * s
    P = np.zeros((M, len(x)))
    ls = np.zeros(len(x))
    pm = np.full(len(x), np.pi ** -0.25)
    pc = np.sqrt(2) * x * pm
    base = -x * x / 2
    P[0], P[1] = pm * np.exp(base), pc * np.exp(base)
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


def eigsys(coef, nlev, hb, M):
    """lowest nlev eigenpairs of -(hb^2/2) d^2 + V in the basis sqrt(s) h_k(s x), s^2 = 1.5/hb"""
    s = np.sqrt(1.5 / hb)
    a = np.sqrt((np.arange(M + 5) + 1) / 2.0)
    J = np.diag(a, 1) + np.diag(a, -1)             # matrix of xi = s x
    Xp = [np.eye(M + 6), J / s]
    for _ in range(2, len(coef)):
        Xp.append(Xp[-1] @ (J / s))
    V = sum(c * Xp[j][:M, :M] for j, c in enumerate(coef))
    J2 = (J @ J)[:M, :M]
    H = hb ** 2 * s ** 2 * (np.diag(np.arange(M) + 0.5) - 0.5 * J2) + V
    w, v = np.linalg.eigh(0.5 * (H + H.T))
    return w[:nlev], v[:, :nlev], s


def orbit(V, E):
    xs = np.linspace(-10, 10, 4001)
    f = V(xs) - E
    i0 = np.argmin(V(xs))
    j = i0
    while f[j] < 0:
        j += 1
    b = brentq(lambda x: V(x) - E, xs[j - 1], xs[j])
    j = i0
    while f[j] < 0:
        j -= 1
    return brentq(lambda x: V(x) - E, xs[j], xs[j + 1]), b


def quant(V, E, x0):
    """T(E) = int_a^b dx/p, I(E) = int_a^b p dx, S(E) = int_a^x0 p dx, t(E) = int_a^x0 dx/p"""
    a, b = orbit(V, E)
    xg = (a + b) / 2 + (b - a) / 2 * CH
    T = np.sum(CW / np.sqrt(2 * (E - V(xg)) / ((xg - a) * (b - xg))))
    th = (GL + 1) * np.pi / 2
    x2 = (a + b) / 2 - (b - a) / 2 * np.cos(th)
    I = np.sum(GW * np.pi / 2 * np.sqrt(2 * (E - V(x2))) * (b - a) / 2 * np.sin(th))
    u = (GL + 1) / 2 * np.sqrt(x0 - a)                  # x = a + u^2 removes the square-root endpoint
    S = np.sum(GW * np.sqrt(x0 - a) / 2 * 2 * u * np.sqrt(2 * (E - V(a + u ** 2))))
    t = np.sum(GW * np.sqrt(x0 - a) / 2 * 2 * u / np.sqrt(2 * (E - V(a + u ** 2))))
    return a, b, T, I, S, t


E1, E2 = 0.2475089541, 0.2020243600          # eq:entropyconstant (V11 [A])
import mpmath as mp
EP = {q: float(-mp.quad(lambda u: (1 / (4 * mp.cosh(mp.pi * u) ** 2)) ** q * mp.re(mp.digamma(mp.mpf(1) / 2 + 1j * u)), [-mp.inf, 0, mp.inf]) / mp.pi) for q in (2, 3)}


def spectrum(cf, fr, N):
    V = Poly(cf)
    a2, b2 = orbit(V, EF0)
    x0 = fr * b2 if fr >= 0 else -fr * a2
    I2 = quant(V, EF0, x0)[3]
    hb = I2 / (np.pi * N)
    M = int(2.5 * N) + 120
    nlev = N + 10
    E, v, s = eigsys(cf, nlev, hb, M)
    EF = 0.5 * (E[N - 1] + E[N])
    aF = orbit(V, EF)[0]
    G = 4000 if N <= 200 else 7000
    xg, wg = leggauss(G)
    lo = aF - 1.5
    xg, wg = lo + (x0 - lo) * (xg + 1) / 2, (x0 - lo) / 2 * wg
    Phi_g = v[:, :N].T @ herm(M, xg, s)
    lam = np.clip(np.linalg.eigvalsh((Phi_g * wg) @ Phi_g.T), 0, 1)
    _, _, T, _, _, t = quant(V, EF, x0)
    LF = 8 * (EF - V(x0)) * T * np.sin(np.pi * t / T) / (np.pi * hb)
    return lam, LF


def ent(lam):
    l = lam[(lam > 1e-300) & (lam < 1 - 1e-16)]
    return float(-(l * np.log(l) + (1 - l) * np.log1p(-l)).sum())


NS = (100, 200, 400)
B = {1: 1.0, 2: 1 / 6, 3: 1 / 30}
for name, (cf, fr) in WELLS.items():
    rows = []
    for N in NS:
        lam, LF = spectrum(cf, fr, N)
        x = lam * (1 - lam)
        rows.append(dict(N=N, LF=LF, m={p: float((x ** p).sum()) for p in (1, 2, 3)}, S=ent(lam), S2=float(-np.log(lam ** 2 + (1 - lam) ** 2).sum())))
    lg = np.log([r['N'] for r in rows])
    def slope(key, p=None):
        y = np.array([r[key][p] if p else r[key] for r in rows])
        return np.polyfit(lg, y, 1)[0]
    sl, tg = slope('m', 1), 1 / (2 * np.pi ** 2)
    sS = slope('S')
    check(abs(sl / tg - 1) < 0.08 and abs(sS - 1 / 6) < 0.01, '%s [1]: slopes of Tr C(1-C) and S against log N (N = 100..400) = %.5f, %.4f; 1/(2 pi^2) = %.5f and 1/6 accepted' % (name, sl, sS, tg))
    check(abs(sS - 1 / 3) > 0.1 and abs(sl / (2 * tg) - 1) > 0.3, '%s [1]: negative control: the slopes <h>/pi^2 (1/pi^2 and 1/3, twice the constant) are rejected' % name)
    dev = {q: [r['m'][q] - (B[q] / (2 * np.pi ** 2) * np.log(r['LF']) + EP[q]) for r in rows] for q in (2, 3)}
    print('   %s [2] Tr[C(1-C)]^p - (B(p,p) log LF/(2 pi^2) + E_p): p=2 %s, p=3 %s; slopes against log N %.5f, %.5f (targets %.5f, %.5f; oscillating corrections, cf. V11 [F] for S^(2))'
          % (name, np.round(dev[2], 4), np.round(dev[3], 4), slope('m', 2), slope('m', 3), B[2] / (2 * np.pi ** 2), B[3] / (2 * np.pi ** 2)))
    check(max(abs(z) for q in (2, 3) for z in dev[q]) < 0.03, '%s [2]: |Tr[C(1-C)]^p - (B(p,p) log LF/(2 pi^2) + E_p)| <= 0.03 for p = 2, 3, N >= 100 (bounded: consistent with the leading term; it does not separate the slope from nearby values at these N)' % name)
    dS = [r['S'] - (np.log(r['LF']) / 6 + E1) for r in rows]
    d2 = [r['S2'] - (np.log(r['LF']) / 8 + E2) for r in rows]
    print('   %s [3] (evidence for ct:conj): S - (log LF/6 + E_1) = %s;  S^(2) - (log LF/8 + E_2) = %s' % (name, np.round(dS, 4), np.round(d2, 4)))
    check(max(abs(z) for z in dS) < 0.02, '%s [3]: |S - (log LF/6 + E_1)| <= 0.02 for N >= 100 (numerical evidence for the entropy constant of Conjecture ct:conj)' % name)

print('RESULT=' + ('PASS' if not FAIL else 'FAIL (%d)' % len(FAIL)) + '  (%.0f s)' % (time.time() - T0))
sys.exit(1 if FAIL else 0)
