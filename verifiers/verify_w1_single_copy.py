#!/usr/bin/env python3
"""Check of prop:singlecopy (a research note): the single-copy entanglement S^(inf) = Tr H_inf(C_L),
H_inf(t) = -log max(t, 1-t), equals ell/12 + E_inf + pi^2 B2({Tr C_L + 1/2})/ell' + O(ell^-4 + L^-b),
ell = log(LF), ell' = ell + gamma_E + 2 log 2, B2(u) = u^2 - u + 1/6 on [0,1).
  [1] E_inf = -(1/pi) int log(1+e^{-2 pi|s|}) Re psi(1/2+is) ds  (the definition) agrees with -int_{-1/2}^{1/2} log[G(1+x)G(1-x)] dx
      (the n -> infinity limit of the Barnes form of E_n), to 1e-20.
  [2] Exact phase lattice G(x_r) = pi r, G(s) = theta_0 + s ell - arg Gamma(1/2+is): the residual of the formula times ell'^4 stays bounded
      for ell = 20, 80, 320 (the O(ell^-4) remainder of the jump computation); with ell in place of ell' it is O(ell^-2) instead (negative control).
  [3] Finite chains a_n = 1 + 0.2 sin(pi n/N), b_n = 0.4 cos(pi n/N), cut n0 = 0.4 N, scan of n_F: the B2 term removes the oscillation
      (max residual drops by a factor > 50), and the offset {Tr C_L} instead of {Tr C_L + 1/2} fails (negative control).
Numerical evidence for the statement; the statement is proved in the paper.
"""
import numpy as np
import mpmath as mp
from scipy.linalg import eigh_tridiagonal
from scipy.special import loggamma

mp.mp.dps = 30
fails = 0


def check(name, ok):
    global fails
    print(("PASS " if ok else "FAIL ") + name)
    fails += not ok


def B2(u):
    u = u - np.floor(u)
    return u * u - u + 1 / 6


# [1] the constant
E1 = -2 / mp.pi * mp.quad(lambda s: mp.log(1 + mp.e ** (-2 * mp.pi * s)) * mp.re(mp.digamma(0.5 + 1j * s)), [0, 1, 5, mp.inf])
E2 = -mp.quad(lambda x: mp.log(mp.barnesg(1 + x) * mp.barnesg(1 - x)), [-0.5, 0, 0.5])
EINF = float(E1)
print(f"  E_inf (definition) = {mp.nstr(E1, 22)};  Barnes form = {mp.nstr(E2, 22)}")
check(f"[1] E_inf = {mp.nstr(E1, 15)}, two forms agree to {mp.nstr(abs(E1 - E2), 3)}", abs(E1 - E2) < 1e-20)

# [2] exact phase lattice
GP0 = float(np.euler_gamma + 2 * np.log(2))
phi = lambda s: np.log1p(np.exp(-2 * np.pi * np.abs(s)))


def lattice_levels(ell, th0, X=7.0):
    # G(s) = th0 + s*ell - arg Gamma(1/2+is) is increasing; solve G = pi r by Newton from s = (pi r - th0)/ell
    G = lambda s: th0 + s * ell - np.imag(loggamma(0.5 + 1j * s))
    rs = np.arange(int(np.floor((th0 - (X + 1) * ell) / np.pi)) - 5, int(np.ceil((th0 + (X + 1) * ell) / np.pi)) + 5)
    s = (np.pi * rs - th0) / ell
    for _ in range(60):
        h = 1e-6
        d = (G(s + h) - G(s - h)) / (2 * h)
        s = s - (G(s) - np.pi * rs) / d
    return s[np.abs(s) <= X]


rows = []
for ell in (20.0, 80.0, 320.0):
    worst, worst_bad = 0.0, 0.0
    for u in np.linspace(0, 0.95, 20):
        xs = lattice_levels(ell, np.pi * u)
        S = phi(xs).sum()
        base = ell / 12 + EINF
        worst = max(worst, abs(S - base - np.pi ** 2 * B2(u) / (ell + GP0)) * (ell + GP0) ** 4)
        worst_bad = max(worst_bad, abs(S - base - np.pi ** 2 * B2(u) / ell) * ell ** 2)
    rows.append((ell, worst, worst_bad))
    print(f"  ell={ell:5.0f}: max_u |residual| ell'^4 = {worst:.3f};   with ell in the denominator: max |residual| ell^2 = {worst_bad:.3f}")
check(f"[2] exact lattice: residual * ell'^4 bounded ({', '.join(f'{r[1]:.2f}' for r in rows)}); with ell: residual*ell^2 -> const "
      f"({', '.join(f'{r[2]:.2f}' for r in rows)}, not O(ell^-4))", max(r[1] for r in rows) < 10 and rows[-1][2] > 1)


# [3] finite chains
def chain(N, nF):
    n = np.arange(1, N + 1); n0 = int(0.4 * N)
    a = (1 + 0.2 * np.sin(np.pi * n / N))[:-1]; b = 0.4 * np.cos(np.pi * n / N)
    E, V = eigh_tridiagonal(b, a)
    muF = 0.5 * (E[nF - 1] + E[nF])
    ab = np.empty(N); ab[0], ab[-1] = a[0], a[-1]; ab[1:-1] = np.sqrt(a[1:] * a[:-1])
    th = np.arccos((muF - b) / (2 * ab)); w = 1 / (2 * ab * np.sin(th))
    wl = np.concatenate([[w[0]], w, [w[-1]]]); varpi = 0.5 * (wl[1:] + wl[:-1])
    tau = np.cumsum(varpi)[:-1] / varpi.sum()
    tc = 0.5 * (tau[n0 - 1] + tau[n0]); dl = tau[n0] - tau[n0 - 1]
    LF = 4 / np.pi * np.sin(th[n0 - 1]) * np.sin(np.pi * tc) / dl          # eq:ttphase
    U = V[:n0, :nF]
    lam = np.clip(np.linalg.eigvalsh(U @ U.T), 0, 1)
    return -np.sum(np.log(np.maximum(lam, 1 - lam))), lam.sum(), np.log(LF)


res = {}
for N in (300, 600):
    d0 = d1 = dbad = 0.0
    for nF in range(int(0.25 * N), int(0.75 * N), max(1, N // 150)):
        S, NA, ell = chain(N, nF)
        base = ell / 12 + EINF
        d0 = max(d0, abs(S - base))
        d1 = max(d1, abs(S - base - np.pi ** 2 * B2(NA + 0.5) / (ell + GP0)))
        dbad = max(dbad, abs(S - base - np.pi ** 2 * B2(NA) / (ell + GP0)))
    res[N] = (d0, d1, dbad)
    print(f"  N={N}: max|S - ell/12 - E_inf| = {d0:.4f};  with the B2 term: {d1:.5f};  with offset {{Tr C}} instead: {dbad:.4f}")
check(f"[3] chains: the B2 term reduces the max residual by > 50 ({res[300][0]/res[300][1]:.0f}x, {res[600][0]/res[600][1]:.0f}x), "
      f"decreasing in N ({res[300][1]:.5f} -> {res[600][1]:.5f}); wrong offset fails ({res[600][2]:.3f})",
      all(r[0] > 50 * r[1] and r[2] > 0.1 for r in res.values()) and res[600][1] < res[300][1])
print("ALL CHECKS PASSED" if fails == 0 else f"{fails} CHECK(S) FAILED")
