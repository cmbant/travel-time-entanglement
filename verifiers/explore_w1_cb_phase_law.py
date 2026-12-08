#!/usr/bin/env python3
"""Numerical evidence for the structure of the central logit spectrum of smooth critical chains.

NOT a validation gate and not a certificate.  Setting: whole chain smooth, Fermi level in the
local band at every site (class of lem:noturn), cut at n0 = frac * N, C = W P W.

E1  Universal two-parameter law.  Fit the central logits (|e| < 9) to
        N(e_j) = j + c,   N(e) = [ ell e - 2 pi Im log Gamma(1/2 + i e/(2 pi)) ] / (2 pi^2)
    over the two parameters (ell, c); report the sup residual (in units of one level) and
    ell - log N against log F_eff with
        F_eff = (4/pi) sin q_F(x0) sin(pi tau0) v_F(x0) int_0^1 dx / v_F(x),
        tau0 = int_0^{x0} dx/v_F / int_0^1 dx/v_F,  v_F = 2 a sin q_F,  cos q_F = (mu - b)/(2a)
    (F_eff is the explicit constant proposed by the parallel two-corner attempt; here it is only
    compared with the fit).
E2  Offset law.  Moving mu across consecutive levels of Y, the fitted offset c satisfies
        c = frac(Tr C) + 1/2   (mod 1)
    to about 3e-4.  (Consequence of the lattice property through the tilted mean
    Nbar(e) = sum_j F(e - e_j); not an independent determination.)
E4  Dual half-line sine kernels.  In the gauge phi_k(1) > 0 the spectral-side operator K' = P W P,
    indexed inward from the Fermi level by m = k_F - k, equals (up to ~ 4/L on 24 levels) the half-line sine
    kernel T_{tau0}(m,m') = sin(pi tau0 (m-m'))/(pi (m-m')), diagonal tau0, tau0 = travel-time fraction;
    and C near the cut equals the arc kernel (1 - phi/pi on the diagonal, -sin(phi (j-j'))/(pi (j-j')) off it,
    phi = q_F) up to O(M^2/L).  (Spectral-side statement proposed in the parallel attempt; reproduced here.)
E3  The Heun-type operator T = (1/2){X - n0 - 1/2, Y - mu} on the left half is tridiagonal.  Its
    Ritz values <u_j, T u_j> in the exact C-eigenvectors are proportional to the logits to ~1%,
    but the residual ||(T - <T>) u_j|| relative to the Ritz spacing does not decrease with N:
    T is not an approximate commutant at the scale of one level.
"""
import numpy as np
import scipy.linalg as sl
from scipy.optimize import least_squares
from scipy.special import loggamma


def chain(N, kind):
    s = (np.arange(1, N + 1) - 0.5) / N
    sa = np.arange(1, N) / N
    if kind == 'hom':
        return np.ones(N - 1), np.zeros(N)
    if kind == 'smooth1':
        return 1 + 0.3 * np.sin(2.3 * sa + 0.4), 0.4 * np.cos(3.1 * s + 0.2)
    if kind == 'smooth2':
        return 1 + 0.25 * np.cos(5 * sa), 0.3 * np.sin(7 * s) + 0.2 * s
    raise ValueError(kind)


def phase(e, ell):
    return (ell * e - 2 * np.pi * np.imag(loggamma(0.5 + 1j * e / (2 * np.pi)))) / (2 * np.pi**2)


def corr(N, kind, mu, n0, mu_list=None):
    a, b = chain(N, kind)
    E, U = sl.eigh_tridiagonal(b, a)
    occ = E <= mu
    Uo = U[:n0, occ]
    return a, b, E, U, Uo @ Uo.T


def central_fit(lam, N, win=9.0):
    t = lam[(lam > 1e-13) & (lam < 1 - 1e-13)]
    e = np.sort(np.log((1 - t) / t))
    w = e[np.abs(e) < win]
    idx = np.arange(len(w))
    r = least_squares(lambda p: phase(w, p[0]) - (idx + p[1]), [np.log(N), 0.0])
    return r.x[0], r.x[1], np.max(np.abs(r.fun)), len(w), e


def F_eff(a, b, mu, n0, N):
    aa = np.concatenate([a, [a[-1]]])
    cq = (mu - b) / (2 * aa)
    vF = 2 * aa * np.sqrt(1 - cq**2)
    tot = np.sum(1 / vF) / N
    tau0 = np.sum(1 / vF[:n0]) / np.sum(1 / vF)
    sq = np.sqrt(1 - cq[n0 - 1]**2)
    return (4 / np.pi) * sq * np.sin(np.pi * tau0) * vF[n0 - 1] * tot, tau0


print("== E1: two-parameter law and the constant F_eff ==")
print("kind mu frac N | ell-logN  log F_eff  diff | sup residual (levels)  #levels used")
for kind, mu, frac in [('hom', 0.0, 0.5), ('hom', 0.0, 1 / 3), ('hom', 0.4, 0.4),
                       ('smooth1', 0.1, 0.5), ('smooth2', -0.1, 0.4)]:
    for N in (800, 1600, 3200):
        n0 = int(N * frac)
        a, b, E, U, C = corr(N, kind, mu, n0)
        lam = np.linalg.eigvalsh(C)
        ell, c, res, m, _ = central_fit(lam, N)
        F, tau0 = F_eff(a, b, mu, n0, N)
        print(f"{kind:8s} {mu:5.2f} {frac:.3f} {N:5d} | {ell-np.log(N):.4f}  {np.log(F):.4f}  "
              f"{ell-np.log(N)-np.log(F):+.4f} | {res:.2e}  {m}")

print("== E2: offset law, smooth1, N=1600, n0=N/2, consecutive Fermi levels ==")
N, kind, frac = 1600, 'smooth1', 0.5
n0 = int(N * frac)
a, b = chain(N, kind)
E, U = sl.eigh_tridiagonal(b, a)
k0 = np.searchsorted(E, 0.1)
devs = []
for k in range(k0, k0 + 12):
    mu = 0.5 * (E[k] + E[k + 1])
    Uo = U[:n0, E <= mu]
    lam = np.linalg.eigvalsh(Uo @ Uo.T)
    ell, c, res, m, _ = central_fit(lam, N)
    cfit = (-c) % 1.0
    d = (cfit - (lam.sum() % 1.0)) % 1.0
    devs.append(d)
    print(f"k={k}  frac(Tr C)={lam.sum() % 1.0:.4f}  c_fit={cfit:.4f}  (c_fit - frac(Tr C)) mod 1 = {d:.4f}  "
          f"ell={ell:.4f}  resid={res:.1e}")
print(f"max |(c_fit - frac TrC) - 1/2| = {np.max(np.abs(np.array(devs) - 0.5)):.2e}")

print("== E3: Heun-type tridiagonal T as a commutant (hom, mu=0, n0=N/2) ==")
print("N  ell  e_j  <T>  ||(T-<T>)u||  Ritz spacing  ratio")
for N in (300, 600, 1200, 2400):
    n0 = N // 2
    a, b, E, U, C = corr(N, 'hom', 0.0, n0)
    lam, V = np.linalg.eigh(C)
    sel = (lam > 1e-12) & (lam < 1 - 1e-12)
    lam, V = lam[sel], V[:, sel]
    e = np.log((1 - lam) / lam)
    o = np.argsort(e)
    e, V = e[o], V[:, o]
    n = np.arange(1, n0 + 1)
    g = n0 + 0.5 - n
    off = 0.5 * (g[:-1] + g[1:]) * a[:n0 - 1]
    T = np.diag(g * (b[:n0] - 0.0)) + np.diag(off, 1) + np.diag(off, -1)
    TV = T @ V
    Tex = np.einsum('ij,ij->j', V, TV)
    res = np.sqrt(np.maximum(np.einsum('ij,ij->j', TV, TV) - Tex**2, 0))
    jj = [x for x in range(len(e)) if 0 < e[x] < 4]
    j = jj[0]
    sp = abs(Tex[j + 1] - Tex[j])
    ratio_T = np.max(np.abs(Tex[np.abs(e) < 8] / np.where(np.abs(e[np.abs(e) < 8]) > 1e-9, e[np.abs(e) < 8], np.nan)
                            - np.nanmean(Tex[np.abs(e) < 8] / np.where(np.abs(e[np.abs(e) < 8]) > 1e-9, e[np.abs(e) < 8], np.nan))))
    print(f"{N:5d} {np.log(N):.2f} {e[j]:.3f} {Tex[j]:.3f}  {res[j]:.4f}  {sp:.4f}  {res[j]/sp:.4f}   "
          f"(max dev of <T>/e from its mean, |e|<8: {ratio_T:.4f})")

print("== E4: dual half-line sine kernels ==")
print("kind mu frac N | tau0 | L*max|K'-T_tau0| (24 levels) | L*max|C-arc|/M^2 (12 sites) , phi")
for kind, mu, frac in [('hom', 0.4, 0.4), ('smooth1', 0.1, 0.5), ('smooth2', -0.1, 0.4)]:
    for N in (800, 1600, 3200):
        n0 = int(N * frac)
        a, b = chain(N, kind)
        E, U = sl.eigh_tridiagonal(b, a)
        U = U * np.sign(U[0, :])[None, :]                  # gauge phi_k(1) > 0
        kF = np.searchsorted(E, mu) - 1
        M = 24
        idx = [kF - m for m in range(M)]
        Kp = U[:n0, idx].T @ U[:n0, idx]
        aa = np.concatenate([a, [a[-1]]])
        cq = (mu - b) / (2 * aa)
        vF = 2 * aa * np.sqrt(1 - cq**2)
        tau0 = np.sum(1 / vF[:n0]) / np.sum(1 / vF)
        m = np.arange(M)
        d = m[:, None] - m[None, :]
        T = np.where(d == 0, tau0, np.sin(np.pi * tau0 * d) / (np.pi * np.where(d == 0, 1, d)))
        errK = N * np.max(np.abs(Kp - T))
        occ = E <= mu
        Pfull = U[:, occ] @ U[:, occ].T
        Mj = 12
        jj = np.arange(Mj)
        Csub = Pfull[np.ix_(n0 - 1 - jj, n0 - 1 - jj)]
        phi = np.arccos((mu - b[n0 - 1]) / (2 * a[n0 - 1]))
        dj = jj[:, None] - jj[None, :]
        Arc = np.where(dj == 0, 1 - phi / np.pi, -np.sin(phi * dj) / (np.pi * np.where(dj == 0, 1, dj)))
        errC = N * np.max(np.abs(Csub - Arc)) / Mj**2
        print(f"{kind:8s} {mu:5.2f} {frac:.2f} {N:5d} | {tau0:.4f} | {errK:6.2f} | {errC:6.2f} , phi={phi:.4f}")
