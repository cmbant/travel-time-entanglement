#!/usr/bin/env python3
"""The Heun commutant of the folded Racah chain as a travel-time commutant (W1 paper, prop:racahtt).

Numerical evidence for prop:racahtt and its remarks; every check names the statement it serves.  The identities (i)-(iii) of the
proposition are exact algebra; they are checked here on finite matrices.

  (1) exact algebra: the Heun operator T_H = {g_H, Y - mu_R}, g_H = q^2 - mu_Q, commutes with P; g_H is tridiagonal in the
      eigenbasis of Y (Leonard duality), so the cross elements (E_l + E_k - 2 mu)(g_H)_{lk} vanish except for the midgap pair.
  (2) the exact link identity 4 a_q^2 - (mu_R - bbar_q)^2 = (4 rho^2 + 7)(m_t^2 - m^2)/4 (m = q+1, rho = R+1); turning point m_t
      beyond the cut; t_R = m_t^2/4 (1 + O(L^-2)).
  (3) g_H = -(m_t^2/2)[cos pi tau_cl - cos pi tau_cl(c)] exactly, tau_cl = (2/pi) arcsin(q/m_t); the discrete link weights integrate to tau_cl
      with error O(L^-2) in the bulk for the continuum total and O(L^-1/2) with the discrete total.
  (4) the discrete travel-time commutant of def:tt (link-centred weights, turning-point total, node at the fold with its unfolded link)
      is an approximate commutant of the Racah chain: ||[A,C]|| <= 0.4/L, ||B~ A^p|| bounded, p <= 4; the exact Heun g has all p bounded.
      Negative regression: the folded first link used as the local coefficient at q = 0 (not the unfolded one) makes ||B~ A^3|| grow like L^(1/2).
  (5) a generic smooth chain with a simple turning point beyond the cut (a(s) = 1 + 0.2 s + 0.1 sin 3s, b(s) = 2.6 s^2 + 0.1 cos 2s,
      mu = 0.3, Dirichlet end, cut at 0.45 of the allowed part): the continuum travel-time profile g = cos(pi tau) with the node-centred
      even extension, continued through the turning point, gives ||[A,C]|| ~ 0.017/L, ||B~ A^p|| bounded for p <= 4 and the near-Fermi
      matrix elements of g equal to the shift model up to O(1/L); negative regression: tau measured from the first site instead of the node.
  (6) delocalisation at the Airy layer: N max_n phi_k(n)^2 near the Fermi level grows like L^(1/3) (it is bounded in the global class,
      lem:noturn); the kernel decay constants of lem:kd for rows in the prefix: C_0 ~ L^(1/6), C_1..C_3 bounded.
"""
import os as _os_pin
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    _os_pin.environ[_v] = "1"  # BLAS thread count changes rounding-level output
def _fl(x, floor=1e-12):
    """Rounding-level residuals print as a bound, not as noise."""
    return f"<{floor:.0e}" if abs(x) < floor else f"{x:.1e}"
import warnings

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq

warnings.filterwarnings("ignore")
ok = True


def check(name, cond, info=""):
    global ok
    ok &= bool(cond)
    print(("PASS " if cond else "FAIL ") + name + (" : " + info if info else ""))


# ------------------------------------------------------------------------------------------------ Racah chain
def racah(L, al, be):
    Q, R = 2 * int(round(al * L / 2)), 2 * int(round(be * L / 2))
    qs = np.arange(0, L + 1, 2).astype(float)
    b = 0.5 * (L * (L + 1) - qs ** 2)
    a = 0.25 * np.sqrt((L - qs[:-1]) * (L - qs[:-1] - 1) * (L + qs[:-1] + 1) * (L + qs[:-1] + 2))   # unfolded links y_o(q)
    a_fold = a.copy()
    a_fold[0] *= np.sqrt(2.0)                                                                        # folded first link
    Y = np.diag(b) + np.diag(a_fold, 1) + np.diag(a_fold, -1)
    E, V = np.linalg.eigh(Y)
    kF = int(np.sum(E <= R * R + 1e-6))
    P = V[:, :kF] @ V[:, :kF].T
    rho = R + 1
    Lam = L * (L + 1)
    mt2 = (2 * rho ** 2 + 3) * (2 * Lam - 2 * rho ** 2 - 3) / (4 * rho ** 2 + 7)
    return dict(L=L, Q=Q, R=R, qs=qs, b=b, a=a, a_fold=a_fold, Y=Y, E=E, V=V, kF=kF, P=P, rho=rho, Lam=Lam, mt2=mt2,
                muR=R * R + 2 * R + 2, muQ=Q * Q + 2 * Q + 2, n0=Q // 2 + 1, N=len(qs))


def T_of(g, Y, mu):
    H = Y - mu * np.eye(len(g))
    return g[:, None] * H + H * g[None, :]


def block(T, n0, phi):
    A = T[:n0, :n0]
    Om = 2 * np.sin(phi) * A[n0 - 1, n0 - 2]
    return A / Om, Om


def metrics(T, P, n0, phi, ps=(1, 2, 3, 4)):
    A, Om = block(T, n0, phi)
    comm = np.linalg.norm((T @ P - P @ T)[:n0, :n0], 2) / abs(Om)
    Bt = P[n0:, :n0]
    return comm, [np.linalg.norm(Bt @ np.linalg.matrix_power(A, p), 2) for p in ps]


def discrete_tau(d, unfold=True):
    """link-centred discrete travel-time fraction from site q=0 to the turning point (weights beyond it vanish)."""
    a, b, mu, N = (d["a"] if unfold else d["a_fold"]), d["b"], d["muR"], d["N"]
    ab = np.empty(N)
    ab[0], ab[-1] = a[0], a[-1]
    ab[1:-1] = np.sqrt(a[1:] * a[:-1])
    c = (mu - b) / (2 * ab)
    allowed = np.abs(c) < 1
    th = np.arccos(np.clip(c, -1, 1))
    w = np.where(allowed, 1 / (2 * ab * np.maximum(np.sin(th), 1e-300)), 0.0)
    varpi = 0.5 * (w[1:] + w[:-1])
    cum = np.concatenate([[0.0], np.cumsum(varpi)])
    return th, cum / cum[-1], allowed


Ls = (200, 400, 800, 1600)
R_ = {L: racah(L, 0.4, 0.5) for L in Ls}

print("== (1) exact algebra: Heun commutant and Leonard duality")
for L in (200, 400, 800):
    d = R_[L]
    N, n0 = d["N"], d["n0"]
    TH = T_of(d["qs"] ** 2 - d["muQ"], d["Y"], d["muR"])
    c = np.linalg.norm(TH @ d["P"] - d["P"] @ TH, 2) / np.linalg.norm(TH, 2)
    G = d["V"].T @ np.diag(d["qs"] ** 2) @ d["V"]
    off = np.max(np.abs(G - np.triu(np.tril(G, 1), -1))) / np.max(np.abs(G))
    check(f"L={L}: [T_H, P] = 0 and X tridiagonal in the Y-eigenbasis", c < 1e-12 and off < 1e-12, f"||[T_H,P]||/||T_H|| = {_fl(c)}; off-tridiagonal / max = {_fl(off)}")

print("== (2) exact link identity, turning point, dual link")
for L, al, be in ((200, 0.4, 0.5), (400, 0.3, 0.6), (1000, 0.4, 0.5)):
    d = racah(L, al, be)
    ks = np.arange(1, len(d["a"]))
    m = d["qs"][ks] + 1
    bbar = 0.5 * (d["b"][ks] + d["b"][ks + 1])
    lhs = 4 * d["a"][ks] ** 2 - (d["muR"] - bbar) ** 2
    rhs = 0.25 * (4 * d["rho"] ** 2 + 7) * (d["mt2"] - m ** 2)
    rel = np.max(np.abs(lhs - rhs) / np.maximum(np.abs(rhs), 1.0))
    allowed_m = m[lhs > 0]
    tR = 0.25 * np.sqrt((L - d["R"]) * (L - d["R"] - 1) * (L + d["R"] + 1) * (L + d["R"] + 2))
    check(f"L={L}, (alpha,beta)=({al},{be}): link identity to {rel:.0e}; last allowed link m = {allowed_m.max():.0f} vs m_t = {np.sqrt(d['mt2']):.2f}; cut Q+1 = {d['Q'] + 1} < m_t",
          rel < 1e-12 and abs(allowed_m.max() - np.sqrt(d["mt2"])) < 3 and d["Q"] + 1 < np.sqrt(d["mt2"]),
          f"t_R/(m_t^2/4) - 1 = {tR / (d['mt2'] / 4) - 1:.2e} (x L^2 = {(tR / (d['mt2'] / 4) - 1) * L ** 2:.2f})")
    check(f"L={L}: t_R = m_t^2/4 (1 + O(L^-2))", abs(tR / (d["mt2"] / 4) - 1) * L ** 2 < 4.0)

print("== (3) g_H as the cosine of the travel time, and the discrete travel time")
for L in Ls:
    d = R_[L]
    qs, n0 = d["qs"], d["n0"]
    mt = np.sqrt(d["mt2"])
    qc = np.sqrt(d["muQ"])
    tcl = lambda q: (2 / np.pi) * np.arcsin(np.clip(q / mt, -1, 1))
    gcl = np.cos(np.pi * tcl(qs)) - np.cos(np.pi * tcl(qc))
    gH = qs ** 2 - d["muQ"]
    err = np.max(np.abs(gH + 0.5 * d["mt2"] * gcl)[qs < mt]) / d["mt2"]
    th, tau, allowed = discrete_tau(d)
    m = qs < 0.8 * mt
    dev_disc_total = np.max(np.abs(tau - tcl(qs))[m])
    # continuum total: the link weights 1/sqrt(m_t^2 - m^2) summed with the midpoint rule (cells of width 2) against the exact arcsine
    mm = qs[:-1] + 1
    cum = np.concatenate([[0.0], np.cumsum(np.where(mm < mt, 1 / np.sqrt(np.maximum(d["mt2"] - mm ** 2, 1e-300)), 0.0))])
    dev_cont_total = np.max(np.abs(4 * cum / np.pi - tcl(qs))[m])
    check(f"L={L}: g_H = -(m_t^2/2)(cos pi tau_cl - cos pi tau_cl(c)) exactly; discrete tau - tau_cl: {dev_disc_total:.1e} (discrete total), {dev_cont_total:.1e} (continuum total)",
          err < 1e-14 and dev_cont_total < 10.0 / L ** 2 and dev_disc_total < 3.0 / np.sqrt(L),
          f"|g_H + (m_t^2/2) g_cl|/m_t^2 = {err:.1e}")

print("== (4) discrete travel-time commutant of the Racah chain (approximate), exact Heun g (exact)")
res_fix, res_nofix, res_heun = [], [], []
for L in Ls:
    d = R_[L]
    n0, P = d["n0"], d["P"]
    for unfold, store in ((True, res_fix), (False, res_nofix)):
        th, tau, allowed = discrete_tau(d, unfold)
        g = np.cos(np.pi * tau)
        g = g - 0.5 * (g[n0 - 1] + g[n0])
        store.append(metrics(T_of(g, d["Y"], d["muR"]), P, n0, th[n0 - 1]))
    th, tau, allowed = discrete_tau(d)
    res_heun.append(metrics(T_of(d["qs"] ** 2 - d["muQ"], d["Y"], d["muR"]), P, n0, th[n0 - 1], ps=(1, 2, 3, 4, 5)))
c = [r[0] for r in res_fix]
check("discrete T (unfolded link at q=0): ||[A,C]|| L <= 0.4 and the weights ||B~ A^p||, p <= 4, are bounded", max(ci * L for ci, L in zip(c, Ls)) < 0.4
      and all(max(r[1]) < 0.2 for r in res_fix),
      "||[A,C]|| = " + ", ".join(f"{x:.1e}" for x in c) + "; max_p S_p = " + ", ".join(f"{max(r[1]):.3f}" for r in res_fix))
s3 = [r[1][2] for r in res_nofix]
check("negative regression: the folded first link as local coefficient makes S_3 grow like L^(1/2)", s3[-1] > 2.0 * s3[0] and np.polyfit(np.log(Ls), np.log(s3), 1)[0] > 0.35,
      "S_3 = " + ", ".join(f"{x:.3f}" for x in s3) + f"; exponent {np.polyfit(np.log(Ls), np.log(s3), 1)[0]:.2f}")
check("exact Heun g: ||[A,C]|| = 0 and S_1..S_5 bounded", max(r[0] for r in res_heun) < 1e-10 and all(max(r[1]) < 0.2 for r in res_heun),
      "S_p at L=1600: " + ", ".join(f"{x:.3f}" for x in res_heun[-1][1]))

print("== (5) generic smooth chain with a simple turning point beyond the cut: smooth travel-time profile")
smax = 1.25
A_ = lambda s: 1 + 0.2 * s + 0.1 * np.sin(3 * s)
B_ = lambda s: 2.6 * s ** 2 + 0.1 * np.cos(2 * s)


def tp_chain(L, mu0=0.3):
    N = int(smax * L)
    s = np.arange(N) / L
    a_link = A_((np.arange(N - 1) + 0.5) / L)
    b = B_(s)
    Y = np.diag(b) + np.diag(a_link, 1) + np.diag(a_link, -1)
    E, V = np.linalg.eigh(Y)
    kF = int(np.sum(E <= mu0))
    muF = 0.5 * (E[kF - 1] + E[kF])
    return dict(L=L, N=N, s=s, Y=Y, E=E, V=V, kF=kF, muF=muF, P=V[:, :kF] @ V[:, :kF].T, a=a_link, b=b)


def tp_profile(d, node):
    """g = cos(pi tau), tau the continuum travel-time fraction from s = node to the turning point, -cosh beyond it (analytic continuation)."""
    muF, N = d["muF"], d["N"]
    st = brentq(lambda s: B_(s) - muF - 2 * A_(s), 0.0, smax)
    om = lambda s: 1.0 / (2 * A_(s) * np.sqrt(max(1 - ((muF - B_(s)) / (2 * A_(s))) ** 2, 1e-300)))
    omf = lambda s: 1.0 / (2 * A_(s) * np.sqrt(max(((B_(s) - muF) / (2 * A_(s))) ** 2 - 1, 1e-300)))
    Tint = lambda s0, s1: quad(lambda u: om(st - u * u) * 2 * u, np.sqrt(max(st - s1, 0.0)), np.sqrt(st - s0), epsabs=1e-13, epsrel=1e-13, limit=400)[0]
    Tf = lambda s1: quad(lambda u: omf(st + u * u) * 2 * u, 0.0, np.sqrt(s1 - st), epsabs=1e-12, epsrel=1e-12, limit=400)[0]
    Ttot = Tint(node, st)
    g = np.array([np.cos(np.pi * Tint(node, s) / Ttot) if s <= st else -np.cosh(np.pi * Tf(s) / Ttot) for s in d["s"]])
    return st, g


out = {"node": [], "site": []}
shifts = []
for L in (100, 200, 400, 800, 1600):
    d = tp_chain(L)
    for key, node in (("node", -1.0 / L), ("site", 0.0)):
        st, g = tp_profile(d, node)
        n0 = int(0.45 * st * L)
        gg = g - 0.5 * (g[n0 - 1] + g[n0])
        ab = np.sqrt(d["a"][n0 - 1] * d["a"][n0 - 2])
        phi = np.arccos((d["muF"] - d["b"][n0 - 1]) / (2 * ab))
        out[key].append(metrics(T_of(gg, d["Y"], d["muF"]), d["P"], n0, phi))
        if key == "node":
            M = 6
            idx = np.arange(d["kF"] - M, d["kF"] + M)
            Vv = d["V"][:, idx]
            G = Vv.T @ (gg[:, None] * Vv)
            cc = 0.5 * (g[n0 - 1] + g[n0])
            shifts.append((np.max(np.abs(G - np.triu(np.tril(G, 1), -1))), np.max(np.abs(np.abs(np.diag(G, 1)) - 0.5)), np.max(np.abs(np.diag(G) + cc))))
Lt = (100, 200, 400, 800, 1600)
cn = [r[0] for r in out["node"]]
check("node-centred smooth profile: ||[A,C]|| L <= 0.03 (falls like 1/L) and S_p bounded for p <= 4", max(c * L for c, L in zip(cn, Lt)) < 0.03 and all(max(r[1]) < 0.2 for r in out["node"]),
      "||[A,C]|| = " + ", ".join(f"{x:.1e}" for x in cn) + "; S_1..S_4 at L=1600: " + ", ".join(f"{x:.3f}" for x in out["node"][-1][1]))
check("near-Fermi matrix elements of g are the shift model up to O(1/L)", all(s[0] * L < 1.0 and s[1] * L < 10 and s[2] * L < 10 for s, L in zip(shifts, Lt)),
      "max|g_lk|(|l-k|>=2) = " + ", ".join(f"{s[0]:.1e}" for s in shifts) + "; |g_(k,k+1)| - 1/2: " + ", ".join(f"{s[1]:.1e}" for s in shifts))
s3 = [r[1][2] for r in out["site"]]
check("negative regression: tau measured from the first site (not the node) makes S_3 grow like L^(1/2)", s3[-1] > 2.5 * s3[0] and np.polyfit(np.log(Lt), np.log(s3), 1)[0] > 0.35,
      "S_3 = " + ", ".join(f"{x:.3f}" for x in s3))

print("== (6) delocalisation and kernel decay at the Airy layer (folded Racah chain)")
amp, C0, C13 = [], [], []
for L in (200, 400, 800, 1600, 3200):
    d = racah(L, 0.4, 0.5)
    near = np.arange(d["kF"] - 3, d["kF"] + 3)
    amp.append(np.mean((d["V"][:, near] ** 2).max(axis=0) * d["N"]))
    Ht = (d["E"] - d["muR"]) / L ** 2
    dd = np.abs(np.subtract.outer(np.arange(d["N"]), np.arange(d["N"]))) + 1.0
    Cs = []
    for i in range(4):
        F = (d["V"] * (np.minimum(Ht, 0.0) ** i * (Ht <= 0))) @ d["V"].T
        Cs.append(np.max(np.abs(F[:d["n0"], :]) * dd[:d["n0"], :] ** (i + 1)))
    C0.append(Cs[0])
    C13.append(Cs[1:])
Ld = (200, 400, 800, 1600, 3200)
e1 = np.polyfit(np.log(Ld), np.log(amp), 1)[0]
e2 = np.polyfit(np.log(Ld), np.log(C0), 1)[0]
check(f"N max_n phi_k^2 near the Fermi level grows like L^{e1:.2f} (L^(1/3) at the Airy layer)", 0.25 < e1 < 0.42, "values " + ", ".join(f"{x:.1f}" for x in amp))
check(f"kernel decay constant C_0 (prefix rows) grows like L^{e2:.2f}; C_1..C_3 bounded", 0.08 < e2 < 0.25 and max(max(c) for c in C13) < 1.0,
      "C_0 = " + ", ".join(f"{x:.2f}" for x in C0) + "; max C_1..C_3 = " + f"{max(max(c) for c in C13):.2f}")

print("ALL PASS" if ok else "SOME FAILED")
raise SystemExit(0 if ok else 1)
