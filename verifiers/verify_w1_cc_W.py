#!/usr/bin/env python3
"""Numerical evidence for Lemma lem:cc-W of notes/continuum_cut.tex: one row of the Fermi kernel near the cut is the sine kernel.

V = x^2/2 + x^4/4, H = -(hbar^2/2) d^2 + V in the Hermite basis sqrt(s) h_k(s x) (s = hbar^{-1/2}), N = number of levels below 2,
E_F the midgap, x0 = 0.55, p0 = sqrt(2(E_F - V(x0))), k = p0/hbar.  Computes W(rho) = (1/k) P(x0, x0 + rho/k), P = sum_{n<N} phi_n(x0) phi_n(y),
against S(rho) = sin(rho)/(pi rho), for hbar = 0.04, 0.02, 0.01, 0.005, and reports
  [1] basis convergence (levels and orthonormality),
  [2] E(hbar, R) = max_{|rho|<=R} |W - S| for R = 1, 4, 16 and E/hbar, E/(hbar R^2)  (the lemma proves <= C hbar^{1/3} log(1/hbar) for |rho| <= hbar^{-1/3};
      the numbers show the true size, O(hbar (1+rho)) from the phase shift V'(x0) rho^2 hbar / (2 p0^2)),
  [3] the sharp cut: |P - P_delta| at delta = hbar^{1/3} with P_delta the Poisson-smoothed projector (weights (1/pi) arctan(delta/|E_n - E_F|)).
Class: numerical evidence only (the proof of the lemma is in the note).
"""
import os as _os_pin
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    _os_pin.environ[_v] = "1"
import numpy as np

COEF = [0, 0, 0.5, 0, 0.25]
X0, EF0 = 0.55, 2.0
ok_all = True


def check(name, cond):
    global ok_all
    ok_all &= bool(cond)
    print(f"  {'PASS' if cond else 'FAIL'}  {name}")


def herm(M, x, s):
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


def eigsys(hb, M, s):
    a = np.sqrt((np.arange(M + 5) + 1) / 2.0)
    J = (np.diag(a, 1) + np.diag(a, -1)) / s
    Xp = [np.eye(M + 6), J]
    for _ in range(2, 5):
        Xp.append(Xp[-1] @ J)
    V = sum(c * Xp[j][:M, :M] for j, c in enumerate(COEF))
    k = np.arange(M)
    H = hb**2 * (np.diag(0.5 * s**2 * (2 * k + 1)) - 0.5 * s**4 * Xp[2][:M, :M]) + V
    return np.linalg.eigh(0.5 * (H + H.T))


def run(hb, Mfac):
    s = hb ** -0.5
    Nest = int(2.0 / hb) + 10
    M = int(Mfac * Nest) + 100
    w, v = eigsys(hb, M, s)
    N = int(np.sum(w < EF0))
    EF = 0.5 * (w[N - 1] + w[N])
    return s, M, w, v, N, EF


print("hbar      N     M   E_F        gap/hbar   orthonormality   level shift when M -> 1.25 M")
res = {}
for hb in (0.04, 0.02, 0.01, 0.005):
    s, M, w, v, N, EF = run(hb, 1.5)
    s2, M2, w2, v2, N2, EF2 = run(hb, 1.9)
    orth = abs(v[:, :N].T @ v[:, :N] - np.eye(N)).max()
    print(f"{hb:6.3f} {N:5d} {M:5d} {EF:10.6f} {(w[N]-w[N-1])/hb:9.4f} {orth:12.2e} {abs(w[:N+2]-w2[:N+2]).max():12.2e}")
    check(f"hbar={hb}: basis converged (shift < 1e-10) and same N", N == N2 and abs(w[:N + 2] - w2[:N + 2]).max() < 1e-10)
    V0 = sum(c * X0**j for j, c in enumerate(COEF))
    p0 = np.sqrt(2 * (EF - V0))
    k = p0 / hb
    rho = np.concatenate([-np.logspace(np.log10(40), -3, 400), [0.0], np.logspace(-3, np.log10(40), 400)])
    ys = X0 + rho / k
    Phi_x0 = (herm(M, [X0], s).T @ v[:, :N])[0]          # phi_n(x0), n<N
    Phi_y = herm(M, ys, s).T @ v[:, :N]                   # phi_n(y)
    W = (Phi_y @ Phi_x0) / k
    S = np.where(rho == 0, 1 / np.pi, np.sin(rho) / (np.pi * np.where(rho == 0, 1, rho)))
    err = W - S
    # Poisson-smoothed projector
    d = hb ** (1 / 3)
    Nt = N + min(600, M - N - 50)                          # levels above Nt carry weight <~ delta/(E_n - E_F), neglected
    wt = np.arctan(d / np.abs(w[:Nt] - EF)) / np.pi
    allv = herm(M, ys, s).T @ v[:, :Nt]
    ax0 = (herm(M, [X0], s).T @ v[:, :Nt])[0]
    sgn = np.where(np.arange(Nt) < N, 1.0, 0.0)
    Pd = (allv @ (ax0 * (sgn - np.sign(sgn - 0.5) * wt)) ) / k   # P_delta = sum phi phi F_delta, F = 1 - w (n<N), +w (n>=N)
    res[hb] = (rho, err, S, W, Pd)
print()
print("[2] E(hbar,R) = max_{|rho|<=R}|W-S|:   rows hbar, columns R = 1, 4, 16, 40; then E/hbar")
for hb, (rho, err, S, W, Pd) in res.items():
    row = [np.abs(err[np.abs(rho) <= R]).max() for R in (1, 4, 16, 40)]
    print(f"  hbar={hb:6.3f}  " + "  ".join(f"{e:9.3e}" for e in row) + "   |  " + "  ".join(f"{e/hb:7.3f}" for e in row))
hbs = list(res)
for R in (1, 4, 16):
    e = [np.abs(res[h][1][np.abs(res[h][0]) <= R]).max() for h in hbs]
    check(f"R={R}: E/hbar bounded (ratio of E/hbar at smallest vs largest hbar < 2.5)", (e[-1] / hbs[-1]) < 2.5 * (e[0] / hbs[0]) and e[-1] < e[0])
rho_h, e_h = [], []
for h in hbs:
    rho, err, *_ = res[h]
    m = np.abs(rho) <= h ** (-1 / 3)
    e_h.append(np.abs(err[m]).max())
    print(f"  hbar={h:6.3f}  max_(|rho|<=hbar^(-1/3)={h**(-1/3):5.2f}) |W-S| = {e_h[-1]:.3e}   hbar^(1/3) log(1/hbar) = {h**(1/3)*np.log(1/h):.3f}")
check("error on |rho| <= hbar^(-1/3) is below the proved bound hbar^(1/3) log(1/hbar)", all(e < h ** (1 / 3) * np.log(1 / h) for e, h in zip(e_h, hbs)))
print()
print("[3] sharp cut: max over |rho|<=16 of |W - W_delta|, W_delta = (1/k) P_delta(x0, x0+rho/k), delta = hbar^(1/3); compared with delta log(1/delta)")
for h in hbs:
    rho, err, S, W, Pd = res[h]
    m = np.abs(rho) <= 16
    dlt = h ** (1 / 3)
    print(f"  hbar={h:6.3f}  max|W - W_delta| = {np.abs(W - Pd)[m].max():.3e}   delta log(1/delta) = {dlt*np.log(1/dlt):.3f}")
    check(f"hbar={h}: |W - W_delta| <= delta log(1/delta)", np.abs(W - Pd)[m].max() <= dlt * np.log(1 / dlt))
print("ALL PASS" if ok_all else "SOME FAIL")
