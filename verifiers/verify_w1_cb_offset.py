#!/usr/bin/env python3
"""The lattice offset of the central logits (W1 paper, Theorem thm:ttoffset).

Numerical evidence for the steps of the proof; every check names its step.  The proof is analytic.

Theorem thm:ttoffset: with Theta_mod(x) = x log(L F) - arg Gamma(1/2 + i x) the eigenvalues x_r of the travel-time block satisfy
Theta(0) + Theta_mod(x_r) in pi Z, and Theta(0)/pi = Tr C + 1/2 (mod 1) up to O(L^-b').
  Step 1  Tr C = sum_{|x_r|<=X} <u_r,C u_r> + Tr C' exactly; Tr C' = #{eigenvalues > 1/2} + E with |E| <= 2 Tr C'(1-C');
          Tr Pi' C(1-C) Pi' <= ||B~ A^3||_HS^2 X^-6 (prop:ttfar).
  Step 2  S = sum_{|x_r|<=X} [nu(2 pi x_r) - 1(x_r<0)] = {t_0} - 1/2 + O(L^-b), t_0 = Theta(0)/pi, by the sawtooth integral.
Corollary cor:ttvar: Tr C(1-C) = [log(L F) + 1 + gamma_E]/(2 pi^2) + O(L^-b) (same steps, h = nu(1-nu) in place of f).
Chains of verify_w1_cb_polywindow.py (A smooth ends, B kinked end, R rough bulk) and the homogeneous chain H; cut fractions
and Fermi levels are varied.  Negative regression: the satellite chain of prop:cbtrap (no lattice, no offset law).
"""
import os as _os_pin
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    _os_pin.environ[_v] = "1"  # BLAS thread count changes rounding-level output
def _fl(x, floor=1e-12):
    """Rounding-level residuals print as a bound, not as noise."""
    return f"<{floor:.0e}" if abs(x) < floor else f"{x:.1e}"
import numpy as np
from scipy.special import loggamma

ok = True


def check(name, cond, info=""):
    global ok
    ok &= bool(cond)
    print(("PASS " if cond else "FAIL ") + name + (" : " + info if info else ""))


def chain(L, kind, mu=None, cut=None):
    n = np.arange(1, L + 1)
    s = n / L
    if kind == "H":
        a, b, m0, c0 = np.ones(L), np.zeros(L), 0.3, 0.5
    elif kind == "A":
        a, b, m0, c0 = 1 + 0.3 * np.sin(2 * np.pi * s) ** 2, 0.3 * np.cos(s), 0.2, 0.5
    else:
        a, b, m0, c0 = 1 + 0.4 * s + 0.2 * np.sin(3 * s), 0.5 * s ** 2 - 0.2 * np.cos(2 * s), 0.15, 0.37
        if kind == "R":
            rng = np.random.default_rng(1)
            a = a + 4 * L ** -2 * rng.uniform(-1, 1, L)
            b = b + 4 * L ** -2 * rng.uniform(-1, 1, L)
    return a[:-1], b, (m0 if mu is None else mu), int((c0 if cut is None else cut) * L)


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
    return dict(P=P, A=A / Om, n0=n0, N=N, F=F, E=E, kF=kF)


def theta_mod(x, N, F):
    return x * np.log(N * F) - np.imag(loggamma(0.5 + 1j * x))


def cdist(a, b):
    """distance of a - b to the nearest integer"""
    return np.abs(np.mod(a - b + 0.5, 1.0) - 0.5)


def offset(d, xmax=2.0):
    """lattice offset t_0 = Theta(0)/pi mod 1 from the eigenvalues |x_r| < xmax, and the circular spread"""
    x = np.linalg.eigvalsh(d["A"])
    x = x[np.abs(x) < xmax]
    t = np.mod(-theta_mod(x, d["N"], d["F"]) / np.pi, 1.0)
    z = np.exp(2j * np.pi * t).mean()
    t0 = np.mod(np.angle(z) / (2 * np.pi), 1.0)
    return t0, np.max(cdist(t, t0))


print("== thm:ttoffset: Theta(0)/pi = Tr C + 1/2 (mod 1)")
for kind in "HABR":
    res = []
    for L in (400, 800, 1600):
        d = setup(*chain(L, kind))
        t0, spread = offset(d)
        trC = np.trace(d["P"][:d["n0"], :d["n0"]])
        res.append((L, cdist(t0, trC + 0.5), spread))
    check(f"chain {kind}", all(r[1] < 3e-3 and r[2] < 1e-2 for r in res) and res[-1][1] < 2e-3 and res[-1][2] < res[0][2],
          "dist(t_0, Tr C+1/2) = " + ", ".join(f"{r[1]:.1e}" for r in res) + " (L=400,800,1600); lattice spread " +
          ", ".join(f"{r[2]:.1e}" for r in res))

print("== thm:ttoffset: varying the Fermi level (twelve-level sweep analogue) and the cut")
res = []
d0 = setup(*chain(800, "A"))
E = d0["E"]
for k in range(396, 408, 2):
    mu = 0.5 * (E[k] + E[k + 1])
    d = setup(*chain(800, "A", mu=mu))
    t0, spread = offset(d)
    res.append(cdist(t0, np.trace(d["P"][:d["n0"], :d["n0"]]) + 0.5))
check("chain A L=800, six consecutive Fermi levels", max(res) < 3e-3, "dist = " + ", ".join(f"{r:.1e}" for r in res))
res = []
for cut in (1 / 3, 0.4, 0.45):
    d = setup(*chain(800, "A", cut=cut))
    t0, spread = offset(d)
    res.append(cdist(t0, np.trace(d["P"][:d["n0"], :d["n0"]]) + 0.5))
check("chain A L=800, cut fractions 1/3, 2/5, 9/20", max(res) < 3e-3, "dist = " + ", ".join(f"{r:.1e}" for r in res))

print("== Step 1 (trace splitting) and Step 2 (sawtooth sum), X = 6")
nu = lambda e: 1 / (1 + np.exp(np.clip(e, -700, 700)))
f = lambda x: nu(2 * np.pi * x) - (x < 0)
X = 6.0
for kind in "ABR":
    d = setup(*chain(1600, kind))
    n0, P, Ah = d["n0"], d["P"], d["A"]
    x, U = np.linalg.eigh(Ah)
    C = P[:n0, :n0]
    inn = np.abs(x) <= X
    Pi = U[:, inn] @ U[:, inn].T
    Pip = np.eye(n0) - Pi
    Cp = U[:, ~inn].T @ C @ U[:, ~inn]          # C' = Pi' C Pi' on Ran Pi'
    lam_p = np.linalg.eigvalsh(Cp)
    trCp = np.trace(Cp)
    E1 = trCp - np.sum(lam_p > 0.5)
    bound_E = 2 * np.sum(np.clip(lam_p * (1 - lam_p), 0, None))
    Bt = P[n0:, :n0]
    lhs = np.trace(Pip @ (C - C @ C) @ Pip)
    rhs = np.linalg.norm(Bt @ np.linalg.matrix_power(Ah, 3)) ** 2 * X ** -6
    t0, _ = offset(d)
    S = np.sum(f(x[inn]))
    trC = np.trace(C)
    check(f"chain {kind} L=1600: Tr C' = #{{>1/2}} + E, |E| <= 2 Tr C'(1-C'); Tr Pi'C(1-C)Pi' <= ||B A^3||_HS^2 X^-6",
          abs(E1) <= bound_E + 1e-12 and lhs <= rhs + 1e-12,
          f"E = {_fl(E1)} <= {_fl(bound_E, 1e-11)}; trace {_fl(lhs)} <= {rhs:.2e}")
    check(f"chain {kind} L=1600: S = {{t_0}} - 1/2 (mod 1) and Tr C = S + o(1) (mod 1)",
          cdist(S, np.mod(t0, 1.0) - 0.5) < 3e-3 and cdist(trC, S) < 3e-3,
          f"dist(S, t_0 - 1/2) = {cdist(S, np.mod(t0, 1.0) - 0.5):.1e}; dist(Tr C, S) = {cdist(trC, S):.1e}")

print("== cor:ttvar: number variance with its constant, Tr C(1-C) = [log(LF)+1+gamma_E]/(2 pi^2) + o(1)")
for kind in "HABR":
    res = []
    for L in (400, 800, 1600, 3200):
        d = setup(*chain(L, kind))
        lam = np.linalg.eigvalsh(d["P"][:d["n0"], :d["n0"]])
        res.append(np.sum(lam * (1 - lam)) - (np.log(d["N"] * d["F"]) + 1 + np.euler_gamma) / (2 * np.pi ** 2))
    check(f"chain {kind}", max(abs(r) for r in res) < 5e-3 and abs(res[-1]) < 0.3 * abs(res[0]),
          "Tr C(1-C) - prediction = " + ", ".join(f"{r:+.1e}" for r in res) + " (L=400,800,1600,3200)")

print("== negative regression prop:cbtrap: satellite chain, no lattice and no offset law")
for L in (400, 800):
    eps = 1e-3
    a = np.concatenate([[eps], np.ones(L - 1), [eps]])
    d = setup(a, np.zeros(L + 2), 0.0, L // 2 + 1)
    t0, spread = offset(d, xmax=1.5)
    check(f"satellite chain L={L}: the eigenvalues of A-hat do not form the lattice (spread > 0.05)", spread > 0.05,
          f"circular spread of Theta_mod(x_r)/pi = {spread:.2f}")

print("RESULT=" + ("PASS" if ok else "FAIL"))
