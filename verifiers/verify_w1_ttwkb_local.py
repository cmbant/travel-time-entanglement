#!/usr/bin/env python3
"""Eigenvector weights near a turning end: the energy-local form of lem:ttwkb(ii) (a research note).

Model: the lattice trap a_n = 1, b_n = 4(2n/L-1)^2 - 1, mu = 0 (L = N); at energy E the turning ends t_pm(E) solve
b(t) = E + 2.  rho_n(E) = min(d_n(E)^{-1/2}, L^{1/3}), d_n(E) = distance of n/L from the nearest turning end at E;
rho_n = rho_n(mu).

 [1] negative control (exact-numeric): for one level with E_k - mu ~ -0.2, fixed, max_n phi_k(n)^2 L / rho_n grows like
     L^{1/3}: the bound phi_k(n)^2 <= C rho_n / L with the energy-independent rho_n fails for |E_k - mu| ~ 1.
 [2] (exact-numeric) the pointwise form with the level's own turning ends, max_n phi_k(n)^2 L / rho_n(E_k), is bounded
     uniformly over levels spread across |E_k - mu| <= delta_1 = 0.3.
 [3] (exact-numeric) the windowed form: sum_{|E_k-mu_F| <= T} phi_k(n)^2 <= C (T + 1/L) rho_n for the sites n within 0.25
     of the left turning end and all T in [1/L, delta_1].
 [4] (exact-numeric) the Schur-test bound used in prop:ttcomm: for sites i, j near the turning end the cross-block matrix
     K_lk = |phi_l(i) phi_k(j)| / ((E_l - mu_F) + (mu_F - E_k)) (levels within delta_1 of mu_F) has norm
     <= C sqrt(rho_i rho_j), with C bounded in L.
"""
import numpy as np
from scipy.linalg import eigh_tridiagonal

MU, D1 = 0.0, 0.3
FAIL = []


def check(ok, msg):
    print(('PASS ' if ok else 'FAIL ') + msg)
    if not ok:
        FAIL.append(msg)


def chain(N):
    t = np.arange(1, N + 1) / N
    return t, 4 * (2 * t - 1) ** 2 - 1, np.ones(N - 1)


def rho(t, E, N):
    r = np.sqrt((E + 3.0)) / 2                     # (2t-1)^2 = (E+3)/4
    tp = np.array([(1 - r) / 2, (1 + r) / 2])
    d = np.maximum(np.min(np.abs(t[:, None] - tp[None, :]), axis=1), 1e-300)
    return np.minimum(d ** -0.5, N ** (1 / 3))


def levels(N, lo, hi):
    t, b, a = chain(N)
    w, V = eigh_tridiagonal(b, a, select='v', select_range=(lo, hi))
    return t, w, V


print('== [1] negative control: energy-independent rho_n at a level E_k - mu ~ -0.2')
r1 = []
for N in [4000, 16000, 64000]:
    t, w, V = levels(N, MU - 0.2 - 2e-3, MU - 0.2 + 2e-3)
    k = np.argmin(np.abs(w - (MU - 0.2)))
    r1.append(np.max(V[:, k] ** 2 * N / rho(t, MU, N)))
    print(f'  N={N:6d}  max_n phi^2 L/rho_n(mu) = {r1[-1]:.3f}   (L^(1/3) = {N ** (1 / 3):.1f})')
g = [r1[i + 1] / r1[i] for i in range(2)]
print(f'  growth per L x4: {g[0]:.3f}, {g[1]:.3f}   (4^(1/3) = {4 ** (1 / 3):.3f})')
check(min(g) > 1.4, 'energy-independent rho_n bound fails: ratio grows like L^{1/3}')

print('== [2] pointwise bound with the level\'s own turning ends rho_n(E_k)')
r2 = []
for N in [2000, 8000, 32000]:
    rmax = 0.0
    for E0 in np.linspace(MU - D1, MU + D1, 7):
        t, w, V = levels(N, E0 - 2e-3, E0 + 2e-3)
        k = np.argmin(np.abs(w - E0))
        rmax = max(rmax, np.max(V[:, k] ** 2 * N / rho(t, w[k], N)))
    r2.append(rmax)
    print(f'  N={N:6d}  max over 7 levels in |E-mu|<=0.3 of max_n phi^2 L/rho_n(E_k) = {rmax:.3f}')
check(max(r2) < 2.5 and r2[-1] < 1.15 * r2[0], 'phi_k(n)^2 <= C rho_n(E_k)/L, C bounded in L')

print('== [3] windowed sum over |E_k - mu_F| <= T at sites near the left turning end')
r3 = []
for N in [2000, 4000, 8000]:
    t, w, V = levels(N, MU - D1 - 0.01, MU + D1 + 0.01)
    wb = np.sort(w)
    i0 = np.searchsorted(wb, MU)
    muF = 0.5 * (wb[i0 - 1] + wb[i0])
    tl = (1 - np.sqrt(MU + 3.0) / 2) / 2
    sites = np.where((t > tl - 0.05) & (t < tl + 0.25))[0]
    rn = rho(t, MU, N)[sites]
    order = np.argsort(np.abs(w - muF))
    dE = np.abs(w - muF)[order]
    cum = np.cumsum(V[sites][:, order] ** 2, axis=1)
    rmax = 0.0
    T = 1.0 / N
    while T <= D1:
        m = np.searchsorted(dE, T, side='right')
        if m > 0:
            rmax = max(rmax, np.max(cum[:, m - 1] / ((T + 1.0 / N) * rn)))
        T *= 1.25
    r3.append(rmax)
    print(f'  N={N:5d}  max_(n,T) sum_(|E_k-mu_F|<=T) phi_k(n)^2 / ((T+1/L) rho_n) = {rmax:.3f}   ({len(sites)} sites, {len(w)} levels)')
check(max(r3) < 3.0 and r3[-1] < 1.15 * r3[0], 'windowed sum <= C (T+1/L) rho_n, C bounded in L')

print('== [4] Schur-test bound ||K|| <= C sqrt(rho_i rho_j) for the cross block near the turning end')
r4 = []
for N in [2000, 4000, 8000]:
    t, w, V = levels(N, MU - D1, MU + D1)
    i0 = np.searchsorted(w, MU)
    muF = 0.5 * (w[i0 - 1] + w[i0])
    up, dn = np.arange(i0, len(w)), np.arange(0, i0)
    y, x = w[up] - muF, muF - w[dn]
    tl = (1 - np.sqrt(MU + 3.0) / 2) / 2
    rmax = 0.0
    for di, dj in [(0.0, 0.0), (0.0, 0.03), (0.01, 0.1), (0.05, 0.05), (0.2, 0.002)]:
        i = int(round((tl + di) * N)) - 1
        j = int(round((tl + dj) * N)) - 1
        K = np.abs(V[i, up])[:, None] * np.abs(V[j, dn])[None, :] / (y[:, None] + x[None, :])
        nr = np.linalg.norm(K, 2)
        rr = rho(t, MU, N)
        rmax = max(rmax, nr / np.sqrt(rr[i] * rr[j]))
    r4.append(rmax)
    print(f'  N={N:5d}  max over 5 site pairs of ||K|| / sqrt(rho_i rho_j) = {rmax:.3f}')
check(max(r4) < 4.0 and r4[-1] < 1.15 * r4[0], '||K^{ij}|| <= C sqrt(rho_i rho_j), C bounded in L')

print()
print('ALL PASS' if not FAIL else f'{len(FAIL)} FAIL')
raise SystemExit(1 if FAIL else 0)
