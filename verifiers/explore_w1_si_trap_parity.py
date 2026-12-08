#!/usr/bin/env python3
"""Exploration (numerical evidence only) for notes/symmetric_intervals.tex, the parity of a centred interval in the harmonic trap.

N fermions in the Hermite functions, A=[-x0,x0], xi=x0/sqrt(2N), parity sectors C_s (s=0 even, 1 odd Hermite index), C_A=C_0+C_1.  Tests, with
(-1)^{N_A}=det(1-2C_A) and LF=8 N xi (1-xi^2)^{3/2} (also with the sector recipe at mu_s, LF_s=8 mu_s xi_s (1-xi_s^2)^{3/2}, mu_s=N-1/2+... as in verify_w1_symmetric_intervals.py):
  [1] cos pi (Tr C_0 - Tr C_1) = (-1)^N xi
  [2] <(-1)^{N_A}> = 2 [G(1/2)G(3/2)]^2 (LF)^{-1/2} [cos pi <N_A> + (-1)^N xi]   (the lattice formula with n_F=N, cos pi tau_1 = xi)
"""
import numpy as np
from numpy.polynomial.legendre import leggauss
import mpmath as mp

G = lambda z: float(mp.barnesg(z))
AMP = 2 * (G(0.5) * G(1.5)) ** 2


def phis(N, x):
    P = np.zeros((N, len(x))); ls = np.zeros(len(x)); pm = np.ones(len(x)) * np.pi ** -0.25; pc = np.sqrt(2) * x * pm; base = -x * x / 2
    P[0] = pm * np.exp(base); P[1] = pc * np.exp(base)
    for n in range(2, N):
        pn = np.sqrt(2 / n) * x * pc - np.sqrt((n - 1) / n) * pm; pm, pc = pc, pn
        big = np.abs(pc) > 1e100
        if big.any():
            f = np.where(big, 1e-100, 1.0); pm, pc = pm * f, pc * f; ls = ls + np.where(big, 100 * np.log(10), 0.0)
        P[n] = pc * np.exp(base + ls)
    return P


def quadC(N, lo, hi):
    t, w = leggauss(2 * N + 300); x = (t + 1) / 2 * (hi - lo) + lo; P = phis(N, x)
    return (P * (w * (hi - lo) / 2)) @ P.T


rows = []
print(f"{'N':>4} {'xi':>4} | {'cos pi dTr':>11} {'(-1)^N xi':>10} {'diff':>9} | {'<(-1)^NA>':>11} {'pred(LF_N)':>11} {'rel':>8} | {'rel(LF_mu)':>10}")
for N in (150, 151, 300, 301):
    for xi in (0.3, 0.6):
        x0 = xi * np.sqrt(2 * N); C = quadC(N, -x0, x0)
        tr, par, mu = [], 1.0, []
        for s in (0, 1):
            idx = np.arange(s, N, 2); Cs = C[np.ix_(idx, idx)]
            tr.append(np.trace(Cs)); par *= np.linalg.det(np.eye(len(idx)) - 2 * Cs); mu.append(idx[-1] + 1.5)
        NA = tr[0] + tr[1]; c1 = np.cos(np.pi * (tr[0] - tr[1])); c2 = (-1) ** N * xi
        LF = 8 * N * xi * (1 - xi ** 2) ** 1.5
        pred = AMP * LF ** -0.5 * (np.cos(np.pi * NA) + c2)
        LFm = np.mean([8 * m * (x0 / np.sqrt(2 * m)) * (1 - x0 ** 2 / (2 * m)) ** 1.5 for m in mu])
        predm = AMP * LFm ** -0.5 * (np.cos(np.pi * NA) + c2)
        scale = AMP * LF ** -0.5
        rel = abs(par - pred) / scale; relm = abs(par - predm) / (AMP * LFm ** -0.5)
        rows.append((abs(c1 - c2), rel, relm))
        print(f"{N:4d} {xi:4.1f} | {c1:+11.5f} {c2:+10.5f} {abs(c1 - c2):9.1e} | {par:+11.3e} {pred:+11.3e} {rel:8.1e} | {relm:10.1e}")
R = np.array(rows)
print(f"max |cos pi(TrC0-TrC1) - (-1)^N xi| = {R[:, 0].max():.2e}")
print(f"max parity error relative to the amplitude 2[G(1/2)G(3/2)]^2 LF^(-1/2): {R[:, 1].max():.2e} (LF at N), {R[:, 2].max():.2e} (LF at mu_s)")
print("CONFIRMED" if R[:, 0].max() < 1e-2 and R[:, 1].max() < 1e-2 else "NOT CONFIRMED")
