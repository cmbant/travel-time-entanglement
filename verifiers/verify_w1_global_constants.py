#!/usr/bin/env python3
"""Exact O(1) constants for chains without turning points, and symmetry-resolved entropies (W1 paper).

Numerical evidence for the statements of Section sec:constants in the global class (def:globalclass); the proofs are analytic.
  thm:tracecore / prop:instances / lem:tttrace : the hypotheses (TC), (FM_alpha) on the travel-time block at X = 6.
  thm:integral (eq:integralFCS, eq:kintegral, eq:Bn), thm:barnes : log chi_L(theta), real-n model integral, B_n = sum of Barnes terms.
  thm:entropy  : S_1, S_2, S_{1/2} = (1+1/n)/12 log(LF) + E_n, F the travel-time scale of eq:ttphase.
  thm:symres   : c_n (eq:cn = eq:cnBarnes, c_1 = 1+gamma_E, dc/dn = 1/2 at n=1, D''(0)), the far-field bound eq:farfield,
                 Tr u_n(C) = s_n^2, and S_n(q) for n = 1/2, 1, 2 at |q - N| < 1.5 against eq:symresn, eq:symres1.
  cor:intoffset: N(e_(q+1)) = q + 1/2 - Tr C (integer-resolved logit lattice).
  rem:renyiosc : the (LF)^(-1/n) cos(2 pi Tr C) term in S_2 (numerical evidence only, not part of thm:entropy).
Chains A (smooth, reflecting ends) and B (kinked end) of verify_w1_cb_offset.py, L = 400, 800, 1600 (400, 1600, 3200 for thm:symres).
Negative regressions: F -> F/2; the Racah scale eq:F at the same cut and filling fractions; equipartition without the c_n terms.
"""
import os as _os_pin
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    _os_pin.environ[_v] = "1"  # BLAS thread count changes rounding-level output
def _fl(x, floor=1e-12):
    """Rounding-level residuals print as a bound, not as noise."""
    return f"<{floor:.0e}" if abs(x) < floor else f"{x:.1e}"
import numpy as np
import mpmath as mp
from scipy.integrate import quad
from scipy.special import loggamma, psi as digamma

ok = True
EG = np.euler_gamma


def check(name, cond, info=""):
    global ok
    ok &= bool(cond)
    print(("PASS " if cond else "FAIL ") + name + (" : " + info if info else ""))


# ---------------------------------------------------------------- chains (as in verify_w1_cb_offset.py)
def chain(L, kind):
    s = np.arange(1, L + 1) / L
    if kind == "A":
        a, b, m0, c0 = 1 + 0.3 * np.sin(2 * np.pi * s) ** 2, 0.3 * np.cos(s), 0.2, 0.5
    else:
        a, b, m0, c0 = 1 + 0.4 * s + 0.2 * np.sin(3 * s), 0.5 * s ** 2 - 0.2 * np.cos(2 * s), 0.15, 0.37
    return a[:-1], b, m0, int(c0 * L)


_cache = {}


def setup(L, kind, full=False):
    if not full and (L, kind) in _cache:
        return _cache[(L, kind)]
    a, b, mu, n0 = chain(L, kind)
    N = len(b)
    Y = np.diag(b) + np.diag(a, 1) + np.diag(a, -1)
    E, V = np.linalg.eigh(Y)
    kF = int(np.sum(E <= mu))
    muF = 0.5 * (E[kF - 1] + E[kF])
    ab = np.concatenate([[a[0]], np.sqrt(a[1:] * a[:-1]), [a[-1]]])
    th = np.arccos((muF - b) / (2 * ab))
    w = 1 / (2 * ab * np.sin(th))
    wl = np.concatenate([[w[0]], w, [w[-1]]])
    varpi = 0.5 * (wl[1:] + wl[:-1])
    tau = np.cumsum(varpi)[:-1] / varpi.sum()
    tc, dl = 0.5 * (tau[n0 - 1] + tau[n0]), tau[n0] - tau[n0 - 1]
    F = 4 / np.pi * np.sin(th[n0 - 1]) * np.sin(np.pi * tc) / (N * dl)
    C = V[:n0, :kF] @ V[:n0, :kF].T
    lam = np.clip(np.linalg.eigvalsh(C), 0, 1)
    al, be = n0 / N, kF / N                                    # Racah scale eq:F at the same fractions (negative control)
    FR = 4 * al * be * (1 - al ** 2 - be ** 2) ** 1.5 / ((1 - al ** 2) * (1 - be ** 2))
    d = dict(lam=lam, ell=np.log(N * F), lF=np.log(N * F), lFR=np.log(N * FR), gF=(E[-1] - E[0]) / (E[kF] - E[kF - 1]))
    if full:
        g = np.cos(np.pi * tau) - 0.5 * (np.cos(np.pi * tau[n0 - 1]) + np.cos(np.pi * tau[n0]))
        H = Y - muF * np.eye(N)
        A = (g[:, None] * H + H * g[None, :])[:n0, :n0]
        d.update(C=C, A=A / (2 * np.sin(th[n0 - 1]) * A[n0 - 1, n0 - 2]))
    else:
        _cache[(L, kind)] = d
    return d


# ---------------------------------------------------------------- model constants
def repsi(xi):
    return np.real(digamma(0.5 + 0.5j * xi))


def kfun(n, th, x):
    """k_{n,theta}(nu(x)), x the logit (eq:Bn)"""
    if x < 0:                                              # k_{n,theta}(t) = k_{n,-theta}(1-t)
        return kfun(n, -th, -x)
    return -n * np.log1p(np.exp(-x)) + np.log(1 + np.exp(1j * th - n * x)) - 1j * th / (1 + np.exp(x))


def Bn(n, th):     # eq:Bn; the real part is even in xi
    return -quad(lambda xi: np.real(kfun(n, th, np.pi * xi)) * repsi(xi), 0, 80, limit=400)[0] / np.pi


def Bbarnes(th):
    b = th / (2 * np.pi)
    return float(mp.log(mp.barnesg(1 + b) * mp.barnesg(1 - b)))


def Hn(n, t):
    t = np.clip(t, 1e-300, 1 - 1e-16)
    if n == 1:
        return -t * np.log(t) - (1 - t) * np.log1p(-t)
    return np.log(t ** n + (1 - t) ** n) / (1 - n)


def En(n):         # eq:entropyconstant
    return -quad(lambda xi: Hn(n, 1 / (1 + np.exp(-np.pi * xi))) * repsi(xi), 0, 80, limit=400)[0] / np.pi


def cint(n):       # eq:cn
    f = lambda t: (np.exp(-t) - np.exp(-t / 2) * (t / (2 * n)) / np.sinh(t / (2 * n))) / (-np.expm1(-t))
    return EG - quad(f, 1e-12, 120, limit=400)[0]


def cbarnes(n):    # eq:cnBarnes
    s = 0.0
    for m in np.arange(-(n - 1) / 2, (n - 1) / 2 + 0.1):
        b = m / n
        s += float(mp.digamma(1 + b) + mp.digamma(1 - b) - 2 + b * (mp.psi(1, 1 + b) - mp.psi(1, 1 - b)))
    return -s / (2 * n)


def hth(th, x):    # h_theta(nu(x)), the von Neumann weight of thm:symres
    if x > 0:
        return (-np.log1p(np.exp(-x)) - np.exp(1j * th - x) * (x + np.log1p(np.exp(-x)))) / (1 + np.exp(1j * th - x))
    return (np.exp(x) * (x - np.log1p(np.exp(x))) - np.exp(1j * th) * np.log1p(np.exp(x))) / (np.exp(x) + np.exp(1j * th))


def Dth(th):
    return -quad(lambda xi: np.real(hth(th, -np.pi * xi)) * repsi(xi), -80, 80, limit=400)[0] / (2 * np.pi)


print("== model constants: eq:kintegral, eq:Bn = Barnes sums, eq:cn = eq:cnBarnes, dc/dn(1) = 1/2, D''(0)")
res = []
for n, th in ((0.5, 1.3), (2.0, 2.0), (1.5, 0.7), (1.0, 2.5)):
    I = quad(lambda x: np.real(kfun(n, th, x)), -80, 80, limit=400)[0]
    res.append(abs(I - (np.pi ** 2 / 6 * (1 / n - n) - th ** 2 / (2 * n))))
check("int k_{n,theta}(nu(x)) dx = pi^2(1/n-n)/6 - theta^2/(2n)", max(res) < 1e-8, f"max error {max(res):.1e}")
e1 = abs(Bn(1, 1.7) - Bbarnes(1.7))
e3 = abs(Bn(3, 1.0) - sum(Bbarnes((1.0 + 2 * np.pi * m) / 3) for m in (-1, 0, 1)))
check("B_1 = log G(1+b)G(1-b) (thm:BG); B_3(theta) = sum_m B(theta_m)", max(e1, e3) < 1e-9, f"errors {e1:.1e}, {e3:.1e}")
res = [abs(cint(n) - cbarnes(n)) for n in (2, 3, 4)]
check("c_n integral = digamma form, n = 2,3,4; c_1 = 1 + gamma_E", max(res) < 1e-9 and abs(cint(1) - 1 - EG) < 1e-10,
      f"c_2,c_3,c_4 = {cint(2):.6f}, {cint(3):.6f}, {cint(4):.6f}; c_1 - 1 - gamma_E = {cint(1) - 1 - EG:.1e}")
h = 1e-4
dc = (cint(1 + h) - cint(1 - h)) / (2 * h)
fd = [-2 * np.pi ** 2 * n * (Bn(n, 0.02) - Bn(n, 0)) * 2 / 0.02 ** 2 - cint(n) for n in (0.5, 2.0)]
check("dc_n/dn at n=1 is 1/2; c_n = -2 pi^2 n B_n''(0) (finite difference, n = 1/2, 2)", abs(dc - 0.5) < 1e-6 and max(map(abs, fd)) < 1e-3,
      f"dc/dn = {dc:.8f}; differences {fd[0]:+.1e}, {fd[1]:+.1e}")
D0, D2 = Dth(0), (Dth(0.02) - Dth(0)) * 2 / 0.02 ** 2
E = {n: En(n) for n in (0.5, 1, 2)}
check("D(0) = -E_1 and D''(0) = (1/2 + gamma_E)/(2 pi^2)", abs(D0 + E[1]) < 1e-9 and abs(D2 - (0.5 + EG) / (2 * np.pi ** 2)) < 1e-5,
      f"D''(0) = {D2:.7f} vs {(0.5 + EG) / (2 * np.pi ** 2):.7f}")
C = {n: cint(n) for n in (0.5, 1, 2)}
BT = {th: Bbarnes(th) for th in (1.0, 2.0)}

print("== prop:instances (G), lem:tttrace: hypotheses (TC), (FM) on the travel-time block at X = 6")
nu = lambda e: 1 / (1 + np.exp(np.clip(e, -700, 700)))
for kind in "AB":
    rows = []
    for L in (800, 1600):
        d = setup(L, kind, full=True)
        x, U = np.linalg.eigh(d["A"])
        inn = np.abs(x) <= 6.0
        Cm = d["C"]
        lr = np.einsum("ir,ij,jr->r", U[:, inn], Cm, U[:, inn])
        Pi = U[:, inn] @ U[:, inn].T
        Pp = np.eye(len(x)) - Pi
        Cp = Pp @ Cm @ Pp
        D = (U[:, inn] * lr) @ U[:, inn].T
        tn = np.sum(np.abs(np.linalg.eigvalsh(Cm - D - Cp)))
        mp_ = np.max(np.linalg.eigvalsh(Cp - Cp @ Cp))
        fm = np.sum((d["lam"] * (1 - d["lam"])) ** 0.25)
        fmb = 2 ** 1.5 * (1 + np.log(16 * d["gF"]) / (0.5 * np.pi ** 2))
        rows.append((np.max(np.abs(lr - nu(2 * np.pi * x[inn]))), tn, mp_, fm, fmb, d["gF"] / L))
    r = rows
    check(f"chain {kind}: calibration, ||C-D-C'||_1, ||C'(1-C')|| small and falling; FM_(1/2) under eq:FMjacobi with gamma_F <= C L",
          all(q[0] < 1e-2 and q[1] < 0.1 and q[2] < 1e-3 and q[3] <= q[4] and q[5] < 30 for q in r) and r[1][1] < r[0][1],
          "; ".join(f"L={L}: {q[0]:.1e}, {q[1]:.1e}, {_fl(q[2])}, {q[3]:.1f}<={q[4]:.1f}, gF/L={q[5]:.1f}" for L, q in zip((800, 1600), r)))

print("== thm:integral, thm:barnes, thm:entropy in the global class (residuals at L = 400, 800, 1600)")
res = {}
for kind in "AB":
    for L in (400, 800, 1600):
        d = setup(L, kind)
        lam, N = d["lam"], d["lam"].sum()
        row = {}
        for lab, lF in (("F", d["lF"]), ("F/2", d["lF"] - np.log(2)), ("Racah", d["lFR"])):
            for th in (1.0, 2.0):
                lc = np.sum(np.log(1 + (np.exp(1j * th) - 1) * lam))
                row[(lab, "chi", th)] = abs(lc - (1j * th * N - th ** 2 / (4 * np.pi ** 2) * lF + BT[th]))
            for n in (0.5, 1, 2):
                row[(lab, n)] = np.sum(Hn(n, lam)) - ((1 + 1 / n) / 12 * lF + E[n])
        res[(kind, L)] = row
for kind in "AB":
    for key, lab, tol in ((1.0, "log chi(theta=1)", 0.004), (2.0, "log chi(theta=2)", 0.04), (0.5, "S_1/2", 0), (1, "S_1", 0.004),
                          (2, "S_2", 0.03)):
        k = ("F", "chi", key) if lab.startswith("log") else ("F", key)
        v = [abs(res[(kind, L)][k]) for L in (400, 800, 1600)]
        if key == 0.5:   # S_1/2 is at the rounding floor: ~1e3 eigenvalues within 1e-16 of 0 or 1 add sqrt(1e-16) each
            check(f"chain {kind}: {lab} residual below 1e-4 (rounding floor)", max(v) < 1e-4, "all < 1e-4 (not printed: rounding-floor values)")
            continue
        check(f"chain {kind}: {lab} residual small and falling", v[2] < tol and v[2] < 0.8 * v[0], ", ".join(f"{x:.1e}" for x in v))
    w = res[(kind, 1600)]
    bad = min(min(abs(w[("F/2",) + k]), abs(w[("Racah",) + k])) / max(abs(w[("F",) + k]), 1e-12) for k in (("chi", 1.0), (1,)))
    check(f"chain {kind} L=1600, negative regressions F/2 and Racah F (eq:F): log chi(1), S_1 residuals at least 5x larger", bad > 5,
          "S_1 residuals F, F/2, Racah: " + ", ".join(f"{w[(lab, 1)]:+.1e}" for lab in ("F", "F/2", "Racah")))

print("== thm:symres: far-field bound, Tr u_n = s_n^2, S_n(q) for n = 1/2, 1, 2 at |q-N| < 1.5")


def exact_symres(lam):
    M = len(lam) + 1
    th = 2 * np.pi * np.arange(M) / M
    z = np.exp(1j * th)[:, None]
    out = {}
    for n in (0.5, 1, 2):
        Zt = np.exp(np.sum(np.log((1 - lam) ** n + z * lam ** n), axis=1))
        out[n] = (np.fft.fft(Zt) / M).real, Zt
    lc = np.clip(lam, 1e-300, 1 - 1e-16)
    den = 1 + (z - 1) * lc
    Y = np.exp(np.sum(np.log(den), axis=1)) * np.sum(((1 - lc) * np.log1p(-lc) + z * lc * np.log(lc)) / den, axis=1)
    out["Y"] = (np.fft.fft(Y) / M).real
    return out, th


def pred(n, ell, dq, c1, cn, S):
    s1, sn = (ell + c1) / (2 * np.pi ** 2), (ell + cn) / (2 * np.pi ** 2 * n)
    if n == 1:
        return S - 0.5 * np.log(2 * np.pi * s1) - 0.5 + (1 - dq ** 2 / s1) / (4 * (ell + c1))
    return S - 0.5 * np.log(2 * np.pi * s1) + np.log(s1 / sn) / (2 * (1 - n)) + dq ** 2 / (2 * (1 - n)) * (n / s1 - 1 / sn)


for kind, Ls in (("A", (400, 1600, 3200)), ("B", (400, 1600, 3200))):
    err, neg, far, un = [], [], True, []
    for L in Ls:
        d = setup(L, kind)
        lam, ell, N = d["lam"], d["ell"], d["lam"].sum()
        ex, th = exact_symres(lam)
        S = {n: np.sum(Hn(n, lam)) for n in (0.5, 1, 2)}
        p = ex[1][0]
        e, ng = 0.0, 0.0
        for q in range(int(np.ceil(N - 1.5)), int(np.floor(N + 1.5)) + 1):
            dq = q - N
            for n in (0.5, 1, 2):
                Sq = (-ex["Y"][q] / p[q] + np.log(p[q])) if n == 1 else np.log(ex[n][0][q] / p[q] ** n) / (1 - n)
                e = max(e, abs(Sq - pred(n, ell, dq, C[1], C[n], S[n])))
                naive = S[n] - 0.5 * np.log(ell / np.pi) + (np.log(n) / (2 * (1 - n)) if n != 1 else -0.5)
                ng = max(ng, abs(Sq - naive), abs(Sq - pred(n, ell - np.log(2), dq, C[1], C[n], S[n])))
        for n in (0.5, 2):
            u = np.sum((lam * (1 - lam)) ** n / ((1 - lam) ** n + lam ** n) ** 2)
            far &= bool(np.all(np.abs(ex[n][1]) <= ex[n][1][0].real * np.exp(-(1 - np.cos(th)) * u) * (1 + 1e-9)))
            un.append(abs(u - (ell + C[n]) / (2 * np.pi ** 2 * n)))
        err.append(e)
        neg.append(ng)
    check(f"chain {kind}: eq:farfield holds at every field (exact inequality); |Tr u_n - s_n^2| < 0.07 (n = 1/2, 2)",
          far and max(un) < 0.07, "|Tr u_n - s_n^2| = " + ", ".join(_fl(x, 1e-4) for x in un))
    check(f"chain {kind}: eq:symresn, eq:symres1 residual at |q-N| < 1.5, n = 1/2, 1, 2, falling in L",
          err[-1] < 0.04 and err[-1] < 0.6 * err[0], "max residual " + ", ".join(f"{x:.1e}" for x in err) + f" (L={Ls})")
    check(f"chain {kind}: negative regressions (no c_n terms; F/2) at least 2x larger", min(neg[i] / err[i] for i in range(len(Ls))) > 2,
          "max residual " + ", ".join(f"{x:.1e}" for x in neg))

print("== cor:intoffset (integer-resolved logit lattice) and rem:renyiosc (oscillating S_2 term, numerical evidence only)")
for kind in "AB":
    rr, red = [], []
    for L in (400, 1600, 3200):
        d = setup(L, kind)
        lam, ell, N = d["lam"], d["ell"], d["lam"].sum()
        lc = np.clip(lam, 1e-300, 1 - 1e-16)
        e = np.sort(np.log((1 - lc) / lc))                       # e[q] is the (q+1)-th smallest logit
        Nf = lambda x: (x / (2 * np.pi) * ell - np.imag(loggamma(0.5 + 1j * x / (2 * np.pi)))) / np.pi
        q0 = int(np.floor(N))
        rr.append(max(abs(Nf(e[q]) - (q + 0.5 - N)) for q in range(q0 - 2, q0 + 3)))
        base = np.sum(Hn(2, lam)) - (1.5 / 12 * ell + E[2])
        osc = -2 * float(mp.gamma(0.75) / mp.gamma(0.25)) * np.exp(-ell / 2) * np.cos(2 * np.pi * N)
        red.append(abs(base) / abs(base - osc))
    check(f"chain {kind}: N(e_(q+1)) = q + 1/2 - Tr C for the five sectors nearest Tr C", max(rr) < 5e-4,
          "max residual " + ", ".join(f"{x:.1e}" for x in rr) + " (L=400,1600,3200)")
    check(f"chain {kind}: the (LF)^(-1/2) cos(2 pi Tr C) term reduces the S_2 residual at least 100-fold", min(red) > 100,
          "reduction factors " + ", ".join(f"{x:.2g}" for x in red))

print("RESULT=" + ("PASS" if ok else "FAIL"))
