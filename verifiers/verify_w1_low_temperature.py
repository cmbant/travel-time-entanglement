#!/usr/bin/env python3
"""Checks for a research note, Proposition prop:lowT (temperature below the level spacing).

Statement guarded, for P_beta = (1+e^{beta H})^{-1}, C_beta = W P_beta W, gamma_0 = half the Fermi gap, beta gamma_0 >= 1:
  eps_1 = ||P_beta - P||_1 <= C e^{-beta gamma_0};   ||[T,P_beta]|| <= ||[T,P]|| + C L^{-1} e^{-beta gamma_0};
  sum_j |lambda_j(C_beta) - lambda_j(C)| <= eps_1 (Lidskii); |Delta Var| <= eps_1; |Delta S_2| <= sup|H_2'| eps_1;
  |Delta S_1| <= eps_1 (1 + log(N/eps_1)).
The proposition is proved in the paper; these are exact inequalities checked on finite chains, plus the constants C (class N).
Chains S and G (smooth, two Dirichlet ends; the chains of the paper's smooth-chain checks), N = 400, 800, 1600, x = beta gamma_0 = 2, 4, 8, 12.
Negative control: the linear profile in place of cos(pi tau) leaves a commutator at the level scale (N ||[T,P_beta]|| = O(1)).
"""
import os
for _k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_k, '4')
import time
import numpy as np
from scipy.special import expit
from scipy.linalg import eigh

T0 = time.time()
ok_all = True


def check(name, cond):
    global ok_all
    ok_all &= bool(cond)
    print(f"  {'PASS' if cond else 'FAIL'}  {name}")


def chain(L, kind):
    s = np.arange(1, L + 1) / L
    if kind == 'S':
        a, b, mu, c0 = 1 + 0.3 * np.sin(2 * np.pi * s) ** 2, 0.3 * np.cos(s), 0.2, 0.5
    else:
        a, b, mu, c0 = 1 + 0.2 * s + 0.1 * np.sin(3 * s), 0.4 * np.cos(2 * s) + 0.1 * s, 0.2, 0.37
    return a[:-1], b, mu, int(c0 * L)


def profile(a, b, muF, n0, linear=False):
    """g of def:tt for two Dirichlet ends (link-centred weights), or a linear ramp."""
    N = len(b)
    ab = np.empty(N); ab[0], ab[-1] = a[0], a[-1]; ab[1:-1] = np.sqrt(a[1:] * a[:-1])
    th = np.arccos((muF - b) / (2 * ab))
    w = 1 / (2 * ab * np.sin(th))
    wl = np.concatenate([[w[0]], w, [w[-1]]])
    varpi = 0.5 * (wl[1:] + wl[:-1])
    tau = np.cumsum(varpi)[:-1] / varpi.sum()
    c = np.cos(np.pi * tau)
    g = c - 0.5 * (c[n0 - 1] + c[n0])
    if linear:
        g = (n0 + 0.5 - np.arange(1, N + 1)) / N
    return g


def hb(t):
    t = np.clip(t, 1e-300, 1 - 1e-16)
    return -(t * np.log(t) + (1 - t) * np.log1p(-t))


rows = []
for kind in ('S', 'G'):
    for N in (400, 800, 1600):
        a, b, mu, n0 = chain(N, kind)
        Y = np.diag(b) + np.diag(a, 1) + np.diag(a, -1)
        E, V = eigh(Y)
        nF = int(np.sum(E <= mu)); muF = 0.5 * (E[nF - 1] + E[nF]); g0 = 0.5 * (E[nF] - E[nF - 1])
        H = Y - muF * np.eye(N)
        P = V[:, :nF] @ V[:, :nF].T
        U = V[:n0]
        lam0 = np.sort(np.linalg.eigvalsh((U[:, :nF]) @ U[:, :nF].T))
        for lin in (False, True):
            g = profile(a, b, muF, n0, linear=lin)
            T = g[:, None] * H + H * g[None, :]
            c0 = np.linalg.norm(T @ P - P @ T, 2)
            for x in (2, 4, 8, 12):
                beta = x / g0
                f = expit(-beta * (E - muF))
                Pb = (V * f) @ V.T
                d = f - (E <= muF)
                eps1 = float(np.sum(np.abs(d)))
                cb = np.linalg.norm(T @ Pb - Pb @ T, 2)
                if lin:
                    rows.append((kind, N, x, 'lin', cb * N))
                    continue
                lamb = np.sort(np.clip(np.linalg.eigvalsh((U * f) @ U.T), 0, 1))
                lid = float(np.sum(np.abs(lamb - lam0)))
                dV = abs(np.sum(lamb * (1 - lamb)) - np.sum(lam0 * (1 - lam0)))
                h2 = lambda t: -np.log(t ** 2 + (1 - t) ** 2)
                dS2 = abs(np.sum(h2(lamb)) - np.sum(h2(lam0)))
                dS1 = abs(np.sum(hb(lamb)) - np.sum(hb(lam0)))
                rows.append((kind, N, x, 'cos', eps1 * np.exp(x), max(cb - c0, 0) * N * np.exp(x), lid <= eps1 * (1 + 1e-9),
                             dV <= eps1, dS2 <= 2 * eps1, dS1 <= eps1 * (1 + np.log(N / eps1)), cb * N))

print("[1] eps_1 e^{x} and N e^{x} (||[T,P_beta]|| - ||[T,P]||), x = beta gamma_0; both bounded => the two bounds of prop:lowT")
for r in rows:
    if r[3] == 'cos':
        print(f"    chain {r[0]} N={r[1]:5d} x={r[2]:3d}:  eps1 e^x = {r[4]:.3f}   N e^x dcomm = {r[5]:.3f}   N||[T,P_b]|| = {r[10]:.3e}")
cs = [r for r in rows if r[3] == 'cos']
check("eps_1 <= C e^{-beta gamma_0} with C <= 3 on every row", max(r[4] for r in cs) <= 3)
check("||[T,P_beta]|| - ||[T,P]|| <= C L^{-1} e^{-beta gamma_0} with C <= 20 on every row", max(r[5] for r in cs) <= 20)
print("[2] exact inequalities: Lidskii, Var, S_2 (sup|H_2'| = 2), von Neumann (Fannes-type)")
check("Lidskii: sum |lambda_j(C_beta) - lambda_j(C)| <= eps_1 on every row", all(r[6] for r in cs))
check("|Delta Var| <= eps_1 on every row", all(r[7] for r in cs))
check("|Delta S_2| <= 2 eps_1 on every row", all(r[8] for r in cs))
check("|Delta S_1| <= eps_1 (1 + log(N/eps_1)) on every row", all(r[9] for r in cs))
print("[3] negative control: linear profile, N ||[T,P_beta]|| at x = 12")
lin = [r for r in rows if r[3] == 'lin' and r[2] == 12]
cos12 = [r for r in cs if r[2] == 12]
for r, s in zip(lin, cos12):
    print(f"    chain {r[0]} N={r[1]:5d}:  linear {r[4]:.3e}   cos(pi tau) {s[10]:.3e}")
check("the linear profile's commutator exceeds the travel-time one by > 100x at x = 12",
      all(r[4] > 100 * s[10] for r, s in zip(lin, cos12)))
print(f"\n{'ALL PASS' if ok_all else 'SOME FAIL'}  ({time.time() - T0:.0f} s)")
