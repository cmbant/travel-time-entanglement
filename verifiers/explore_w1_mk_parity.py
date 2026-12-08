#!/usr/bin/env python3
"""Numerical evidence for conj:mk-parity (notes/master_cuts.tex): the block parity <(-1)^{N_A}> of a K-cut configuration on one orbit
is the sum over all 2^K charge assignments sigma in {+1,-1}^K of [G(1/2)G(3/2)]^K prod_i (LF_i^sigma)^{-1/4} exp(i pi (sum_i sigma_i <N_{A_i}> + c_A n_F)),
LF_i^sigma the scale of eq:mkscaleI with the signs s replaced by sigma, A_i = {1..n_i} the prefixes, c_A = 1 if N is in A (lem:mkdecomp).
Chain (two Dirichlet ends, no reflection symmetry): a_l = 1 + 0.3 cos(2 pi ((l+1/2)/L - 0.37)), b_n = 0.3 cos(2 pi (n/L - 0.21)) + 0.2 sin(pi n/L), L = N+1.
Configurations: K = 2 (two intervals positions), 3 (A reaching the right end), 4 (two intervals); eight consecutive fillings n_F ~ 0.45 N; N = 400, 800, 1600.
  [1] the error relative to the amplitude [G(1/2)G(3/2)]^K prod_i (LF_i)^{-1/4} (sigma = s) decreases with N and is < 2e-2 at N = 1600.
  [2] NEGATIVE: the principal terms sigma = +-s alone (the continuation of thm:mkmaster(ii) to theta = pi) miss by O(1) of the amplitude
      at some filling, in every configuration and at every N.
Exploration: numerical evidence only.
"""
import itertools
import numpy as np
import mpmath as mp
from scipy.linalg import eigh_tridiagonal

GG = float(mp.barnesg(0.5) * mp.barnesg(1.5))
fails = 0


def check(name, ok):
    global fails
    print(("PASS " if ok else "FAIL ") + name)
    fails += not ok


def chain(N, nF):
    L = N + 1; n = np.arange(1, N + 1)
    a = 1 + 0.3 * np.cos(2 * np.pi * ((np.arange(1, N) + 0.5) / L - 0.37)); b = 0.3 * np.cos(2 * np.pi * (n / L - 0.21)) + 0.2 * np.sin(np.pi * n / L)
    E, V = eigh_tridiagonal(b, a); mu = 0.5 * (E[nF - 1] + E[nF]); U = V[:, :nF]
    ab = np.r_[a[0], np.sqrt(a[1:] * a[:-1]), a[-1]]
    th = np.arccos(np.clip((mu - b) / (2 * ab), -1, 1)); w = 1 / (2 * ab * np.sin(th))
    wl = np.r_[w[0], w, w[-1]]; vp = 0.5 * (wl[1:] + wl[:-1]); tau = np.cumsum(vp) / vp.sum()   # tau[m-1] = tau_m
    return U, th, tau


def scales(t, L1, sig):
    K = len(t); out = []
    for i in range(K):
        LF = L1[i]
        for j in range(K):
            if j != i:
                LF *= (np.sin(np.pi * (t[i] + t[j]) / 2) / abs(np.sin(np.pi * (t[i] - t[j]) / 2))) ** (sig[i] * sig[j])
        out.append(LF)
    return np.array(out)


def one(N, nF, fr, s):
    U, th, tau = chain(N, nF); K = len(fr); cuts = [int(round(f * N)) for f in fr]
    t = [0.5 * (tau[m - 1] + tau[m]) for m in cuts]
    L1 = [4 * np.sin(th[m - 1]) * np.sin(np.pi * tt) / (np.pi * (tau[m] - tau[m - 1])) for m, tt in zip(cuts, t)]
    Ni = [np.sum(U[:m] ** 2) for m in cuts]
    inA = np.zeros(N, bool); start = [0] + cuts
    for i in range(K):                        # s_i = +1 iff site n_i (0-based n_i - 1) is in A
        if s[i] == 1: inA[start[i]:cuts[i]] = True
    cA = 1 if s[-1] == -1 else 0
    if cA: inA[cuts[-1]:] = True
    lam = np.linalg.eigvalsh(U[inA] @ U[inA].T); par = np.prod(1 - 2 * lam)
    amp = GG ** K * np.prod(scales(t, L1, s) ** -0.25)
    full = princ = 0
    for sig in itertools.product((1, -1), repeat=K):
        term = GG ** K * np.prod(scales(t, L1, sig) ** -0.25) * np.exp(1j * np.pi * (np.dot(sig, Ni) + cA * nF))
        full += term
        if sig == tuple(s) or sig == tuple(-x for x in s): princ += term
    return abs(par - full.real) / amp, abs(par - princ.real) / amp, abs(full.imag) / amp


CFG = [((0.12, 0.55), (-1, 1)), ((0.3, 0.8), (-1, 1)), ((0.15, 0.4, 0.7), (-1, 1, -1)), ((0.1, 0.3, 0.55, 0.8), (-1, 1, -1, 1))]
res = {}
for N in (400, 800, 1600):
    for fr, s in CFG:
        r = np.array([one(N, nF, fr, s) for nF in range(int(0.45 * N), int(0.45 * N) + 8)])
        res[(N, fr)] = (r[:, 0].max(), r[:, 1].max(), r[:, 2].max())
        print(f"  N={N:5d} K={len(fr)} cuts at {fr}: max rel. error {r[:, 0].max():.2e}; principal terms only: max rel. error {r[:, 1].min():.2f}; "
              f"max |Im| {r[:, 2].max():.0e}")
ok = all(res[(1600, fr)][0] < 0.6 * res[(400, fr)][0] and res[(1600, fr)][0] < 2e-2 for fr, _ in CFG)
check("[1] the 2^K-term sum: relative error decreases from N=400 to 1600 and is < 2e-2 at N=1600 (" +
      ", ".join(f"K={len(fr)}: {res[(400, fr)][0]:.1e}->{res[(1600, fr)][0]:.1e}" for fr, _ in CFG) + ")", ok)
check("[2] NEGATIVE: principal terms alone miss by >= " + f"{min(v[1] for v in res.values()):.2f} of the amplitude (max over fillings, min over N and configurations)",
      min(v[1] for v in res.values()) > 0.3)
print("ALL CHECKS PASSED" if fails == 0 else f"{fails} CHECK(S) FAILED")
