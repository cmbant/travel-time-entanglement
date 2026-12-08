#!/usr/bin/env python3
"""Chains with kinks and coefficient noise: what the global class needs (W1 paper, rem:weakclass, prop:ttfar, prop:ttcomm, thm:cbglobal).

Numerical evidence for the statement that (S_2) can be replaced by (S_1) and (V) (total variation of the first differences
<= C L^-1/2) when the weights are taken to order p <= 2 only; every check names the statement it serves.  The proofs are analytic.

Chains (single Dirichlet-end chains, no turning point, mu = 0.2, cut at N/2, (F_g) holds):
  S    : a = 1 + 0.3 sin^2(2 pi s), b = 0.3 cos s                                                     (smooth control, (S_2))
  K1   : a = 1 + 0.3|s - 0.3|, b = 0.3 cos s + 0.2|s - 0.3|     kink at s = 0.3 inside the prefix     ((V), not (S_2))
  K2   : the same with the kink at s = 0.7 beyond the cut                                             ((V), not (S_2))
  N    : S plus independent uniform noise of size L^(-3/2) in every a_n, b_n                          (sum |Delta^2| ~ L^(-1/2): borderline (V))
  N1   : S plus noise of size L^-1 (violates (V); (S_1) holds): negative control for the commutator and the weights p = 3, 4

Checks: ||B~ A^p||, p = 1, 2 bounded; ||[A-hat, C]|| small and falling; the logit lattice (distance of the logits of C from 2 pi spec(A-hat));
the offset law dist(Theta(0)/pi, Tr C + 1/2) and the variance constant of cor:ttvar.  Weights p = 3 and 4 are reported: they grow on K1, N and N1.
"""
import numpy as np
from scipy.special import loggamma

ok = True


def check(name, cond, info=""):
    global ok
    ok &= bool(cond)
    print(("PASS " if cond else "FAIL ") + name + (" : " + info if info else ""))


def chain(L, kind):
    n = np.arange(1, L + 1)
    s = n / L
    a, b = 1 + 0.3 * np.sin(2 * np.pi * s) ** 2, 0.3 * np.cos(s)
    if kind in ("K1", "K2"):
        k = 0.3 if kind == "K1" else 0.7
        a, b = 1 + 0.3 * np.abs(s - k), 0.3 * np.cos(s) + 0.2 * np.abs(s - k)
    if kind in ("N", "N1"):
        rng = np.random.default_rng(3)
        eps = L ** -1.5 if kind == "N" else 1.0 / L
        a, b = a + eps * rng.uniform(-1, 1, L), b + eps * rng.uniform(-1, 1, L)
    return a[:-1], b, 0.2, L // 2


def setup(a, b, mu, n0):
    N = len(b)
    Y = np.diag(b) + np.diag(a, 1) + np.diag(a, -1)
    E, V = np.linalg.eigh(Y)
    kF = int(np.sum(E <= mu))
    muF = 0.5 * (E[kF - 1] + E[kF])
    ab = np.empty(N)
    ab[0], ab[-1] = a[0], a[-1]
    ab[1:-1] = np.sqrt(a[1:] * a[:-1])
    th = np.arccos((muF - b) / (2 * ab))
    w = 1 / (2 * ab * np.sin(th))
    wl = np.concatenate([[w[0]], w, [w[-1]]])
    varpi = 0.5 * (wl[1:] + wl[:-1])
    tau = np.cumsum(varpi)[:-1] / varpi.sum()
    g = np.cos(np.pi * tau)
    g = g - 0.5 * (g[n0 - 1] + g[n0])
    H = Y - muF * np.eye(N)
    T = g[:, None] * H + H * g[None, :]
    P = V[:, :kF] @ V[:, :kF].T
    A = T[:n0, :n0]
    Om = 2 * np.sin(th[n0 - 1]) * A[n0 - 1, n0 - 2]
    tc = 0.5 * (tau[n0 - 1] + tau[n0])
    dl = tau[n0] - tau[n0 - 1]
    F = 4 / np.pi * np.sin(th[n0 - 1]) * np.sin(np.pi * tc) / (N * dl)
    return dict(P=P, A=A / Om, T=T, n0=n0, N=N, F=F, Om=Om)


def argG(y):
    return np.imag(loggamma(0.5 + 1j * np.asarray(y)))


def cdist(a, b):
    return np.abs(np.mod(a - b + 0.5, 1.0) - 0.5)


def measures(L, kind):
    d = setup(*chain(L, kind))
    P, A, n0, T = d["P"], d["A"], d["n0"], d["T"]
    comm = np.linalg.norm((T @ P - P @ T)[:n0, :n0], 2) / abs(d["Om"])
    Bt = P[n0:, :n0]
    S = [np.linalg.norm(Bt @ np.linalg.matrix_power(A, p), 2) for p in (1, 2, 3, 4)]
    C = P[:n0, :n0]
    lam = np.linalg.eigvalsh(C)
    xs = np.linalg.eigvalsh(A)
    mid = lam[(lam > 1e-9) & (lam < 1 - 1e-9)]
    e = np.log((1 - mid) / mid)
    lat = 2 * np.pi * xs[np.abs(2 * np.pi * xs) < 8]
    dev = np.max([np.min(np.abs(e - v)) for v in lat])
    # offset: Theta(0)/pi from the levels |x_r| < 2, versus Tr C + 1/2
    x2 = xs[np.abs(xs) < 2.0]
    t = np.mod(-(x2 * np.log(d["N"] * d["F"]) - argG(x2)) / np.pi, 1.0)
    t0 = np.mod(np.angle(np.exp(2j * np.pi * t).mean()) / (2 * np.pi), 1.0)
    off = cdist(t0, np.trace(C) + 0.5)
    var = np.sum(lam * (1 - lam)) - (np.log(d["N"] * d["F"]) + 1 + np.euler_gamma) / (2 * np.pi ** 2)
    return comm, S, dev, off, var


Ls = (400, 800, 1600)
res = {}
for kind in ("S", "K1", "K2", "N", "N1"):
    res[kind] = [measures(L, kind) for L in Ls]
    print(f"   chain {kind} done")

for kind in ("S", "K1", "K2", "N"):
    r = res[kind]
    check(f"chain {kind}: ||B~ A^p||, p = 1, 2 bounded; ||[A-hat, C]|| <= 3e-4 and falling", all(max(m[1][:2]) < 0.12 for m in r) and all(m[0] < 3e-4 for m in r) and r[-1][0] < r[0][0],
          "S_1, S_2 at L=1600: " + ", ".join(f"{x:.3f}" for x in r[-1][1][:2]) + "; ||[A,C]|| = " + ", ".join(f"{m[0]:.1e}" for m in r))
    check(f"chain {kind}: logits of C within 1e-2 of 2 pi spec(A-hat) on |e| < 8 and falling; offset law and variance constant", r[-1][2] < 1e-2 and r[-1][2] < r[0][2] * 1.5 + 1e-3 and r[-1][3] < 1e-3 and abs(r[-1][4]) < 1e-3,
          "logit dev = " + ", ".join(f"{m[2]:.1e}" for m in r) + "; dist(t_0, Tr C+1/2) = " + ", ".join(f"{m[3]:.1e}" for m in r) + "; V - pred = " + ", ".join(f"{m[4]:+.1e}" for m in r))

print("== weights of order 3 and 4 (reported; they need (S_2) and more) and the negative control N1 (violates (V))")
for kind in ("K1", "N", "N1"):
    r = res[kind]
    print(f"   {kind}: S_3 = " + ", ".join(f"{m[1][2]:.3f}" for m in r) + "; S_4 = " + ", ".join(f"{m[1][3]:.2f}" for m in r))
check("kink (K1): S_4 grows by a factor >= 5 over L = 400..1600, S_2 does not", res["K1"][-1][1][3] > 5 * res["K1"][0][1][3] and res["K1"][-1][1][1] < 1.2 * res["K1"][0][1][1])
check("noise L^-1 (violates (V)): S_3 grows by a factor >= 3 while S_2 stays bounded; the commutator is >= 50 times that of the smooth chain at L = 1600",
      res["N1"][-1][1][2] > 3 * res["N1"][0][1][2] and max(m[1][1] for m in res["N1"]) < 0.12 and res["N1"][-1][0] > 50 * res["S"][-1][0],
      "||[A,C]|| = " + ", ".join(f"{m[0]:.1e}" for m in res["N1"]))
print("ALL PASS" if ok else "SOME FAILED")
raise SystemExit(0 if ok else 1)
