#!/usr/bin/env python3
"""Krawtchouk chain: exact travel-time commutant and the far-zone class (W1 paper, prop:bisp(i), def:globalclass (O), def:tt).

Chain a_n = sqrt(p q (n+1)(N-n))/N, b_n = (p(N-n) + q n)/N on 0..N (eigenvectors Krawtchouk polynomials, spectrum k/N).
  A. [exact identity, checked to rounding] D_mu(t) = 4pq t(1-t) - (mu - p - (q-p)t)^2 has leading coefficient -1 (sympy), so cos(pi tau)
     is affine in t; and for the affine profile g = (t_- + t_+ - 2n/N)/(t_+ - t_-) - c_cut, [T,P] = 0 to rounding (self-duality: position is
     tridiagonal in the eigenbasis).
  B. [numerical evidence] the far-zone margin of (O): sigma(b_n - mu_F) - a_n - a_{n-1} >= c on the far zones n < N(t_- - delta_0) and
     n > N(t_+ + delta_0), with the hopping vanishing at the chain ends.
  C. [numerical evidence] the profile of def:tt (affine continuation on the layers, constant on the far zones) has ||[T,P]|| exponentially
     small in N; clamping at the turning point instead (no layer) leaves N^2||[T,P]|| growing (negative regression).
  D. [numerical evidence] Theorem cbglobal / cor:ttvar on this chain: calibration max|<u,Cu> - nu(2 pi x)| and the variance against
     (log(LF) + 1 + gamma_E)/(2 pi^2) with the orbit F of thm:ttphase.
"""
import time

import numpy as np
import sympy as sp

ok = True
EG = 0.5772156649015329


def check(name, cond, info=""):
    global ok
    ok &= bool(cond)
    print(("PASS " if cond else "FAIL ") + name + (" : " + info if info else ""))


t0 = time.time()
t, p_, mu_ = sp.symbols("t p mu")
q_ = 1 - p_
D = 4 * p_ * q_ * t * (1 - t) - (mu_ - p_ - (q_ - p_) * t) ** 2
lead = sp.simplify(sp.Poly(sp.expand(D), t).LC())
check("A. D_mu is quadratic in t with leading coefficient -1 for all p, mu", lead == -1, f"leading coefficient = {lead}")


def chain(N, p):
    q = 1 - p
    n = np.arange(N + 1)
    a = np.sqrt(p * q * (n[:-1] + 1) * (N - n[:-1])) / N
    b = (p * (N - n) + q * n) / N
    return a, b


def setup(N, p, mu, x0, clamp_delta):
    a, b = chain(N, p)
    Y = np.diag(b) + np.diag(a, 1) + np.diag(a, -1)
    E, V = np.linalg.eigh(Y)
    kF = int(np.sum(E <= mu))
    muF = 0.5 * (E[kF - 1] + E[kF])
    q = 1 - p
    # zeros of D at muF: D = -(t - t-)(t - t+)
    A2, A1, A0 = -1.0, 4 * p * q + 2 * (muF - p) * (q - p), -(muF - p) ** 2
    disc = A1 ** 2 - 4 * A2 * A0
    tm, tp = sorted([(-A1 + s * np.sqrt(disc)) / (2 * A2) for s in (1, -1)])
    x = np.arange(N + 1) / N
    G = (tm + tp - 2 * x) / (tp - tm)
    if clamp_delta is not None:
        lo, hi = tm - clamp_delta, tp + clamp_delta
        G = np.where(x < lo, (tm + tp - 2 * lo) / (tp - tm), G)
        G = np.where(x > hi, (tm + tp - 2 * hi) / (tp - tm), G)
    n0 = int(round(x0 * N))
    g = G - 0.5 * (G[n0] + G[n0 + 1])
    H = Y - muF * np.eye(N + 1)
    T = g[:, None] * H + H * g[None, :]
    P = V[:, :kF] @ V[:, :kF].T
    return dict(a=a, b=b, E=E, V=V, kF=kF, muF=muF, tm=tm, tp=tp, G=G, g=g, n0=n0, H=H, T=T, P=P, x=x)


p, mu, x0 = 0.5, 0.2, 0.42
Ns = (400, 800, 1600)
print("== A. exact commutant for the affine profile")
for N in Ns:
    d = setup(N, p, mu, x0, None)
    c = np.linalg.norm(d["T"] @ d["P"] - d["P"] @ d["T"], 2)
    check(f"N={N}: ||[T,P]|| <= 1e-12 for the affine profile", c <= 1e-12, f"||[T,P]|| = {c:.1e}; t_-, t_+ = {d['tm']:.4f}, {d['tp']:.4f}")

print("== B. far-zone margin of (O)")
delta0 = 0.05
for N in Ns:
    d = setup(N, p, mu, x0, delta0)
    a, b = d["a"], d["b"]
    al = np.concatenate([[0.0], a, [0.0]])
    marg = []
    for n in range(N + 1):
        tt = n / N
        if tt < d["tm"] - delta0:
            marg.append((b[n] - d["muF"]) * 1 - al[n] - al[n + 1]) if b[n] > d["muF"] else marg.append((d["muF"] - b[n]) - al[n] - al[n + 1])
        elif tt > d["tp"] + delta0:
            marg.append((d["muF"] - b[n]) - al[n] - al[n + 1]) if d["muF"] > b[n] else marg.append((b[n] - d["muF"]) - al[n] - al[n + 1])
    check(f"N={N}: min over the far zones of |b_n - mu_F| - a_n - a_(n-1) >= 0.01 (hopping a_0 = {a[0]:.3f})", min(marg) >= 0.01, f"min margin = {min(marg):.4f}")

print("== C. profile of def:tt (constant on the far zones) vs clamp at the turning point")
v1, v0 = [], []
for N in Ns:
    d1 = setup(N, p, mu, x0, delta0)
    d0 = setup(N, p, mu, x0, 0.0)
    v1.append(N * N * np.linalg.norm(d1["T"] @ d1["P"] - d1["P"] @ d1["T"], 2))
    v0.append(N * N * np.linalg.norm(d0["T"] @ d0["P"] - d0["P"] @ d0["T"], 2))
check("far zones beyond delta_0 = 0.05: N^2||[T,P]|| falls exponentially (<= 1e-6 at N=1600, decreasing)", v1[-1] <= 1e-6 and v1[-1] < v1[0],
      "N^2||[T,P]|| = " + ", ".join(f"{v:.1e}" for v in v1))
check("negative regression: clamp at the turning point, N^2||[T,P]|| grows", v0[-1] > v0[0] > 1, "N^2||[T,P]|| = " + ", ".join(f"{v:.1f}" for v in v0))

print("== D. calibration and variance (cut 0.42 N)")
for N in Ns:
    d = setup(N, p, mu, x0, delta0)
    n0 = d["n0"]
    A = np.arange(0, n0 + 1)
    C = d["P"][np.ix_(A, A)]
    a, b, muF = d["a"], d["b"], d["muF"]
    # corner scale Omega_T and orbit F (thm:ttphase): F = 4 sin(phi) sin(pi tau_c) / (pi L delta_c)
    ab = np.sqrt(a[n0 - 1] * a[n0])
    phi = np.arccos((muF - b[n0]) / (2 * ab))
    Om = 2 * np.sin(phi) * (d["g"][n0 - 1] + d["g"][n0]) * a[n0 - 1]
    tA, U = np.linalg.eigh(d["T"][np.ix_(A, A)])
    lam = np.einsum("ir,ij,jr->r", U, C, U)
    e = 2 * np.pi * tA / Om
    sel = np.abs(e) <= 2 * np.pi * 1.5
    cal = np.max(np.abs(lam[sel] - 1 / (1 + np.exp(e[sel]))))
    tau = np.arccos(np.clip(d["G"], -1, 1)) / np.pi
    tauc, dc = 0.5 * (tau[n0] + tau[n0 + 1]), tau[n0 + 1] - tau[n0]
    LF = 4 * np.sin(phi) * np.sin(np.pi * tauc) / (np.pi * dc)
    V_L = np.trace(C - C @ C)
    res = V_L - (np.log(LF) + 1 + EG) / (2 * np.pi ** 2)
    check(f"N={N}: calibration <= 5e-3 and |variance residual| <= 5e-3", cal <= 5e-3 and abs(res) <= 5e-3,
          f"calibration {cal:.1e}; LF = {LF:.1f}; V - V_pred = {res:+.1e}")

print(f"runtime {time.time() - t0:.1f} s")
print("ALL PASS" if ok else "SOME CHECKS FAILED")
