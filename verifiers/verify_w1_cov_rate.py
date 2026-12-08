#!/usr/bin/env python3
"""Check for paper/parts/gluing.tex, Proposition prop:mkcov (far-field covariance with a rate) and its use in thm:mkmaster(i),
together with lem:cg-eig(iii) and lem:ttmat at delta = L^{-2/3} log L.

Statement guarded: for cuts i<j of a K-cut configuration on an orbit with turning ends,
    Cov_ij = sum_{x<=n_i<n_j<y} P(x,y)^2 = (1/2pi^2) log[ sin(pi(t_i+t_j)/2) / sin(pi(t_j-t_i)/2) ] + O(L^{-1/3} log L),
and hence the K-cut variance has the single-cut rate. Numerical evidence (class N): the proof is in the paper.
Chain: lattice harmonic trap a_n = 1, b_n = 4(2n/N-1)^2, Fermi level mu = 0 (two simple turning ends, the trap of Fig. trap);
tau from the continuum travel time int dx / sqrt(4 - (mu - b(x))^2) across the orbit, cut positions at link midpoints.

  [1] |Cov - formula| for three cut pairs, N = 500 ... 4000: max error * N^{1/3} / log N decreases (the proved rate holds with room);
      forbidden-tail mass sum_{F_delta} phi_{(0)}^2 at delta = N^{-2/3} log N (lem:cg-eig(iii)) and shift matrix element |<phi_0, cos(pi tau) phi_1>| - 1/2 (lem:ttmat).
  [2] the K = 2 variance against sum_i (ell_i + 1 + gamma_E)/2pi^2 with ell_i from eq:mkscaleI (cross ratio with images), N = 4000.
  [3] negative controls: dropping the image factor (s_+ term) or using the site fraction n/N for tau fails by > 10x the error.
"""
import time
import numpy as np
from scipy.integrate import quad
from scipy.linalg import eigh

T0 = time.time()
ok_all = True
G = float(np.euler_gamma)


def check(name, cond):
    global ok_all
    ok_all &= bool(cond)
    print(f"  {'PASS' if cond else 'FAIL'}  {name}")


def trap(N, mu=0.0, V0=4.0):
    n = np.arange(1, N + 1)
    b = V0 * (2 * n / N - 1.0) ** 2
    Y = np.diag(b) + np.diag(np.ones(N - 1), 1) + np.diag(np.ones(N - 1), -1)
    E, V = eigh(Y)
    nF = int(np.sum(E <= mu))
    P = V[:, :nF] @ V[:, :nF].T
    xm = 0.5 * (1 - np.sqrt((mu + 2) / V0))
    vel = lambda x: np.sqrt(max(4 - (mu - V0 * (2 * x - 1) ** 2) ** 2, 1e-300))
    Tot = quad(lambda x: 1 / vel(x), xm, 1 - xm, limit=400)[0]
    tau = lambda m: quad(lambda x: 1 / vel(x), xm, (m + 0.5) / N, limit=400)[0] / Tot   # link (m, m+1)
    return P, tau, V[:, nF - 1], V[:, nF], xm, vel, Tot


def cov(P, ni, nj):
    return float(np.sum(P[:ni, nj:] ** 2))      # sites x <= n_i, y > n_j (1-based n_i -> rows 0..n_i-1)


def formula(ti, tj, images=True):
    sp, sm = np.sin(np.pi * (ti + tj) / 2), np.sin(np.pi * (tj - ti) / 2)
    return np.log((sp if images else 1.0) / sm) / (2 * np.pi ** 2)


pairs = [(0.20, 0.35), (0.22, 0.55), (0.18, 0.45)]   # none symmetric about the centre, where the image factor is 1
Ns = [500, 1000, 2000, 4000]
print("[1] far-field covariance on the lattice trap (turning ends at x = 0.146, 0.854)")
scaled = []
ttmat_scaled = []
fdelta_mass = []
ctrl = []
last_data = None
for N in Ns:
    P, tau, phi0, phi1, xm, vel, Tot = trap(N)
    if N == Ns[-1]:
        last_data = (P, tau)
    errs = []
    for fi, fj in pairs:
        ni, nj = int(fi * N), int(fj * N)
        c = cov(P, ni, nj)
        errs.append(abs(c - formula(tau(ni), tau(nj))))
        if N == Ns[-1]:
            ctrl.append((abs(c - formula(tau(ni), tau(nj), images=False)), abs(c - formula(ni / N, nj / N))))
    e = max(errs)
    fac = N ** (1 / 3) / np.log(N)
    scaled.append(e * fac)
    delta = N ** (-2 / 3) * np.log(N)
    x = np.arange(1, N + 1) / N
    F_mask = (x <= xm - delta) | (x >= 1 - xm + delta)
    fm = float(np.sum(phi0[F_mask] ** 2))
    fdelta_mass.append(fm)
    # lem:ttmat shift matrix element for G(tau) = cos(pi tau) (nonsingular theta = arccos((1-2x)/(1-2xm)) quadrature)
    allowed = (x > xm) & (x < 1 - xm)
    th_grid = np.linspace(0.0, np.pi, 20001)
    x_grid = 0.5 - (0.5 - xm) * np.cos(th_grid)
    integrand = (0.5 - xm) * np.sin(th_grid) / np.sqrt(np.maximum(4.0 - (4.0 * (2.0 * x_grid - 1.0) ** 2) ** 2, 1e-300))
    integrand[0] = integrand[-1] = (0.5 - xm) / np.sqrt(32.0 * (0.5 - xm) ** 2)
    cum = np.zeros_like(th_grid)
    cum[1:] = np.cumsum(0.5 * (integrand[:-1] + integrand[1:]) * np.diff(th_grid))
    tau_sites = np.interp(np.arccos(np.clip((0.5 - x[allowed]) / (0.5 - xm), -1.0, 1.0)), th_grid, cum / cum[-1])
    gG = np.where(allowed, 0.0, np.where(x <= xm, 1.0, -1.0))
    gG[allowed] = np.cos(np.pi * tau_sites)
    tm_err = abs(abs(float(np.dot(phi0, gG * phi1))) - 0.5)
    ttmat_scaled.append(tm_err * fac)
    print(f"    N={N:5d}  max|Cov - formula| = {e:.2e}   x N^(1/3)/log N = {e * fac:.2e}   F_delta mass = {fm:.2e}   |ttmat - 1/2| = {tm_err:.2e}")
check("max error * N^{1/3} / log N decreases with N (rate at least L^{-1/3} log L)", all(scaled[k + 1] < scaled[k] * 1.05 for k in range(len(scaled) - 1)))
check("error at N = 4000 below 1e-3", scaled[-1] / (Ns[-1] ** (1 / 3) / np.log(Ns[-1])) < 1e-3)
check("lem:cg-eig(iii): forbidden-tail mass at delta = N^{-2/3} log N below 1e-20 across N = 500..4000", max(fdelta_mass) < 1e-20)
check("lem:ttmat: shift matrix element error * N^{1/3} / log N below 3e-3 across N = 500..4000 (and below 3e-4 at N = 4000)", max(ttmat_scaled) < 3e-3 and ttmat_scaled[-1] < 3e-4)

print("[2] K = 2 variance at N = 4000 against the master formula (eq:mkscaleI)")
N = 4000
P, tau = last_data
a = np.ones(N - 1)
n = np.arange(1, N + 1)
b = 4 * (2 * n / N - 1.0) ** 2
ok2 = []
for fi, fj in pairs:
    ni, nj = int(fi * N), int(fj * N)
    A = np.arange(ni, nj)                         # sites n_i+1 .. n_j (0-based)
    C = P[np.ix_(A, A)]
    lam = np.linalg.eigvalsh(C)
    Vlat = float(np.sum(lam * (1 - lam)))
    ti, tj = tau(ni), tau(nj)
    # single-cut scale with the orbit travel time (Result res:constants): LF = (4/pi) sin q_F sin(pi tau) v_F L T_orb
    def LF1(m, t):
        x = (m + 0.5) / N
        qF = np.arccos(np.clip((0.0 - 4 * (2 * x - 1) ** 2) / 2, -1, 1))
        vF = 2 * np.sin(qF)
        xm = 0.5 * (1 - np.sqrt(0.5))
        Tot = quad(lambda y: 1 / np.sqrt(max(4 - (4 * (2 * y - 1) ** 2) ** 2, 1e-300)), xm, 1 - xm, limit=400)[0]
        return 4 / np.pi * np.sin(qF) * np.sin(np.pi * t) * vF * N * Tot
    cross = np.sin(np.pi * (ti + tj) / 2) / np.sin(np.pi * (tj - ti) / 2)   # s_i s_j = -1 for an interval
    ell = [np.log(LF1(ni, ti) / cross), np.log(LF1(nj, tj) / cross)]
    pred = sum((l + 1 + G) / (2 * np.pi ** 2) for l in ell)
    print(f"    cuts ({fi},{fj}): V_lat = {Vlat:.6f}  pred = {pred:.6f}  resid = {Vlat - pred:+.2e}")
    ok2.append(abs(Vlat - pred) < 3e-3)
check("K = 2 variance within 3e-3 of the master formula for all three intervals", all(ok2))

print("[3] negative controls at N = 4000")
for (fi, fj), (ni_err, site_err) in zip(pairs, ctrl):
    print(f"    cuts ({fi},{fj}): no images {ni_err:.2e}, site fraction for tau {site_err:.2e}")
emax = scaled[-1] / (Ns[-1] ** (1 / 3) / np.log(Ns[-1]))
check("dropping the images fails by > 10x the error for every pair", all(c[0] > 10 * emax for c in ctrl))
check("site fraction n/N in place of tau fails by > 10x the error for every pair", all(c[1] > 10 * emax for c in ctrl))

print(f"\n{'ALL PASS' if ok_all else 'SOME FAIL'}  ({time.time() - T0:.0f} s)")
raise SystemExit(0 if ok_all else 1)
