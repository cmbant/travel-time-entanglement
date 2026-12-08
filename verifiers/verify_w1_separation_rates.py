#!/usr/bin/env python3
"""Checks for notes/separation_rates.tex (rates for the separation of cuts), sections S1--S6.

Claim class: S1 is an exact identity (checked to rounding on random matrices); S2--S6 are numerical evidence for the lemmas of the
note, which are proved there.  Nothing here proves a rate: the proved exponents are far smaller than the measured ones (S6).
  S1  lem:sr-duh: second-order Duhamel identities for Tr(A^n - A0^n) and for the resolvent (random block matrices).
  S2  lem:sr-nuc: fixed-partition Legendre expansion of Pi(u,u') reproduces the kernel; sum_i |a_i|_BV |b_i|_BV stays bounded as an arc of Y~ shrinks.
  S3  ||Pi g||_4 <= sqrt(2) ||g||_4 on random trigonometric polynomials (Riesz projection, Hollenbeck--Verbitsky constant).
  S4  lem:sr-tail(d): ||(z-T_S)^{-1}||_{L^p} <= (1+8N) w^2 and the tail constant 2 C_m (1+8N) w^3 (exponent a = 1/2-1/p) of (z-T_S)^{-1} f,
      real z (p = 4, N = c4) and complex z on the logit lens (p = 4/(2-d0), N = N_p(beta_z) of lem:sr-wriesz), arcs down to length 1e-3 (grid).
  S5  lem:tm-strong (trap_multicut.tex, (G2q)): trap per-mode defect, in the bulk <= C(1+k^2)/(N delta^{3/2}) (sign s_k=(-1)^{N-1-k}), off the bulk mass <= C delta^{1/2}.
  S6  thm:sr-main / cor:sr-gtheta: residuals R(f) = D(f) + 2<f>|Z|^2 for f = t^3 - t, g_theta, H_1, H_2 on the Dirichlet chain and in the trap (they decay).
"""
import sys
import numpy as np
from numpy.polynomial.legendre import leggauss, legval
from scipy.sparse.linalg import LinearOperator, gmres

rng = np.random.default_rng(1)
FAILS = []


def check(name, ok, detail=""):
    print(("PASS " if ok else "FAIL ") + name + ("  " + detail if detail else ""))
    if not ok:
        FAILS.append(name)


def s1_duhamel():
    worst = 0.0
    for _ in range(5):
        nx, ny = 7, 5
        AX = rng.standard_normal((nx, nx)); AX = AX + AX.T
        AY = rng.standard_normal((ny, ny)); AY = AY + AY.T
        W = rng.standard_normal((nx, ny))
        A0 = np.block([[AX, np.zeros((nx, ny))], [np.zeros((ny, nx)), AY]])
        V = np.block([[np.zeros((nx, nx)), W], [W.T, np.zeros((ny, ny))]])
        A = A0 + V
        mp = np.linalg.matrix_power
        for n in range(2, 9):
            lhs = np.trace(mp(A, n) - mp(A0, n))
            rhs = sum((a + 1) * np.trace(mp(A0, a) @ V @ mp(A, n - 2 - a) @ V) for a in range(n - 1))
            worst = max(worst, abs(lhs - rhs) / (1 + abs(lhs)))
        for z in (17.3, -4.1, 2.0 + 3.0j):
            I = np.eye(nx + ny); R0 = np.linalg.inv(z * I - A0); R = np.linalg.inv(z * I - A)
            lhs = np.trace(R - R0); rhs = np.trace(R0 @ R0 @ V @ R @ V)
            worst = max(worst, abs(lhs - rhs) / (1 + abs(lhs)))
    check("S1 second-order Duhamel identities (polynomial n<=8 and resolvent), relative error", worst < 1e-9, f"{worst:.1e}")


def Pi_kernel(u, v):
    return 1j / (4 * np.sin(np.pi * (u - v) / 2))


def s2_nuc():
    delta = 0.2
    X = [(-0.9, -0.4)]
    sums = []
    rec = 0.0
    for eps in (1e-1, 1e-2, 1e-4):
        Y = [(0.0, 0.3), (0.5, 0.5 + eps)]
        M0 = int(np.ceil(8 / delta)); ell = 2 / M0
        xg, wg = leggauss(60)
        ug = np.linspace(X[0][0], X[0][1], 401)
        tot = 0.0
        for al in range(M0):
            lo = -1 + al * ell; hi = lo + ell
            pieces = [(max(lo, a), min(hi, b)) for a, b in Y if min(hi, b) > max(lo, a)]
            if not pieces:
                continue
            up = lo + (xg + 1) * ell / 2
            K = Pi_kernel(ug[:, None], up[None, :])
            for n in range(26):
                cn = np.zeros(n + 1); cn[n] = 1
                pn = np.sqrt((2 * n + 1) / ell) * legval(xg, cn)        # orthonormal on J_alpha
                c = (K * (wg * ell / 2) * pn[None, :]).sum(1)
                a_bv = 3 * np.abs(c).max() + np.abs(np.diff(c)).sum()
                xx = np.linspace(-1, 1, 2001); pp = np.sqrt((2 * n + 1) / ell) * legval(xx, cn)
                b_bv = (2 * len(pieces) + 1) * np.abs(pp).max() + np.abs(np.diff(pp)).sum()
                tot += a_bv * b_bv
            # reconstruction of the kernel at a point of J_alpha
            v0 = lo + 0.37 * ell
            approx = 0
            for n in range(26):
                cn = np.zeros(n + 1); cn[n] = 1
                pn = np.sqrt((2 * n + 1) / ell) * legval(xg, cn)
                c = (Pi_kernel(ug[200], up) * (wg * ell / 2) * pn).sum()
                approx += c * np.sqrt((2 * n + 1) / ell) * legval((v0 - lo) * 2 / ell - 1, cn)
            rec = max(rec, abs(approx - Pi_kernel(ug[200], v0)))
        sums.append(tot)
    check("S2a fixed-partition Legendre expansion reproduces Pi(u,u') (26 terms)", rec < 1e-10, f"max error {rec:.1e}")
    check("S2b sum |a|_BV |b|_BV bounded as an arc of Y~ shrinks 1e-1 -> 1e-4", max(sums) < 1.5 * min(sums),
          "sums " + ", ".join(f"{s:.3g}" for s in sums))


# ---- grid model of L^2(Gamma), Gamma = [-1,1), n points ----
NG = 2 ** 14
UG = -1 + 2 * (np.arange(NG) + 0.5) / NG
KS = np.fft.fftfreq(NG, d=1.0 / NG)


def Pi_apply(g):
    """Pi = e^{i pi u/2} Pi_+ e^{-i pi u/2}, Pi_+ = projection onto frequencies j >= 0 of e^{i pi j u}."""
    h = np.fft.fft(g * np.exp(-0.5j * np.pi * UG))
    h[KS < 0] = 0
    return np.fft.ifft(h) * np.exp(0.5j * np.pi * UG)


def lp(g, p):
    return (np.sum(np.abs(g) ** p) * 2 / NG) ** (1 / p)


def tail(g, K):
    h = np.fft.fft(g * np.exp(-0.5j * np.pi * UG)) / NG
    kk = KS  # modes e^{i pi (k+1/2) u}, k = KS
    return np.sqrt(2 * np.sum(np.abs(h[np.abs(kk) > K]) ** 2))


def s3_riesz():
    worst = 0.0
    for _ in range(40):
        m = rng.integers(4, 400)
        c = rng.standard_normal(2 * m + 1) + 1j * rng.standard_normal(2 * m + 1)
        g = sum(c[j + m] * np.exp(1j * np.pi * (j + 0.5) * UG) for j in range(-m, m + 1, max(1, m // 20)))
        g = g + 3 * (UG > 0.3)  # add a jump
        worst = max(worst, lp(Pi_apply(g), 4) / lp(g, 4))
    check("S3 ||Pi g||_4 / ||g||_4 <= sqrt(2) on random trigonometric polynomials plus a jump", worst <= np.sqrt(2) + 1e-6, f"max {worst:.3f}")


def s4_resolvent():
    c4 = np.sqrt(2)
    arcs = [(-0.95, -0.6), (-0.3, -0.299), (0.1, 0.4), (0.55, 0.552), (0.7, 0.9)]
    S = np.zeros(NG, bool)
    for a, b in arcs:
        S |= (UG >= a) & (UG < b)
    m = len(arcs); Cm = 2 + (1 + c4) * (4 * m) ** 0.25
    f = S * np.cos(3 * UG)
    fbv = 1 + np.abs(np.diff(np.r_[f, f[0]])).sum()
    worst4, worsttail, slopes = 0.0, 0.0, []
    zs = [(z, 4.0, c4) for z in (-0.5, -0.1, -0.02, 1.02, 1.3)]
    for d0 in (0.25, 0.1):                       # complex z on the lens contour z = nu(2 pi (x +- i d0)), |beta_z| = 1/2 - d0
        p = 4 / (2 - d0); th = 4 / p - 1
        for x in (-0.6, 0.0, 0.4):
            for sg in (1, -1):
                z = 1 / (1 + np.exp(2 * np.pi * (x + sg * 1j * d0)))
                beta = np.angle((z - 1) / z) / (2 * np.pi)
                Np = c4 ** (1 - th) * np.cos(np.pi * abs(beta) / th) ** (-th)
                zs.append((z, p, Np))
    for z, p, Np in zs:
        if abs(np.imag(z)) < 1e-14:
            z = float(np.real(z)); d = min(abs(z), abs(z - 1))
        else:
            d = abs(np.imag(z)) if 0 <= np.real(z) <= 1 else min(abs(z), abs(z - 1))
        w = 1 + 1 / d; a = 0.5 - 1 / p
        T = lambda v: S * Pi_apply(S * v)
        op = LinearOperator((NG, NG), matvec=lambda v, z=z: z * v - T(v), dtype=complex)
        u, info = gmres(op, f.astype(complex), rtol=1e-12, restart=200, maxiter=200)
        assert info == 0, info
        worst4 = max(worst4, (lp(u, p) / lp(f, p)) / ((1 + 8 * Np) * w ** 2))
        Ks = np.array([16, 64, 256, 1024])
        tl = np.array([tail(u, K) for K in Ks])
        worsttail = max(worsttail, np.max(tl * Ks ** a / (2 * Cm * (1 + 8 * Np) * w ** 3 * fbv)))
        if p == 4.0: slopes.append(np.polyfit(np.log(Ks), np.log(tl), 1)[0])
    check("S4a ||(z-T_S)^{-1} f||_p <= (1+8N) w^2 ||f||_p, 5 arcs (two of length 1e-3), 5 real z and 12 complex lens z", worst4 <= 1, f"max ratio {worst4:.3f}")
    check("S4b tail ||Q_{>K} u_z|| <= 2 C_m (1+8N) w^3 K^{-a} |f|_BV", worsttail <= 1, f"max ratio {worsttail:.2e}")
    print("     measured tail slopes in K (proved bound -1/4):", ", ".join(f"{s:.2f}" for s in slopes))


def hermite_functions(nmax, x):
    """phi_0..phi_nmax on the grid x (stable three-term recurrence)."""
    out = np.zeros((nmax + 1, len(x)))
    out[0] = np.pi ** -0.25 * np.exp(-x ** 2 / 2)
    if nmax >= 1:
        out[1] = np.sqrt(2) * x * out[0]
    for n in range(1, nmax):
        out[n + 1] = np.sqrt(2 / (n + 1)) * x * out[n] - np.sqrt(n / (n + 1)) * out[n - 1]
    return out


def hermite_top(N, x, kmax):
    """phi_{N-1-k}, k=0..kmax, on the grid x by the recurrence with a running log-scale (no underflow at large N)."""
    logs = -x ** 2 / 2 - 0.25 * np.log(np.pi)
    p0 = np.ones_like(x); p1 = np.sqrt(2) * x
    keep = {}
    for n in range(1, N):
        if n - 1 >= N - 1 - kmax:
            keep[n - 1] = p0 * np.exp(logs)
        p0, p1 = p1, np.sqrt(2 / (n + 1)) * x * p1 - np.sqrt(n / (n + 1)) * p0
        big = np.maximum(np.abs(p0), 1e-300)
        sc = np.where(big > 1e100, big, 1.0)
        p0, p1, logs = p0 / sc, p1 / sc, logs + np.log(sc)
    keep[N - 1] = p0 * np.exp(logs)
    return keep


def s5_trap_modes():
    """In-bulk defect at a fixed bulk cut delta (the proved form (1+k^2)/(N delta^{3/2})), and the off-bulk mass ~ delta^{1/2}."""
    delta = 0.05
    worst, table, offb = 0.0, [], 0.0
    for N in (100, 400, 1600):
        a = np.sqrt(2 * N)
        x = np.linspace(-1.25 * a, 1.25 * a, 80001); dx = x[1] - x[0]
        ph = hermite_top(N, x, 8)
        B = np.abs(x) <= a * (1 - delta)
        xb = np.clip(x / a, -1, 1)
        tau = 1 - np.arccos(xb) / np.pi
        c = np.where(B, 1 / (np.pi * np.sqrt(np.maximum(a * a - x * x, 1e-30))), 0)
        alpha = 0.5 * (x * np.sqrt(np.maximum(a * a - x * x, 0)) + a * a * np.arcsin(xb)) + np.pi * a * a / 4 - np.pi / 4
        row = []
        for k in range(0, 9):
            Je = np.where(B, np.sqrt(2 * c) * np.cos(alpha - np.pi * (k + 0.5) * tau), 0)
            phk = ph[N - 1 - k]
            sk = (-1) ** (N - 1 - k)
            dk = np.sqrt(np.sum(B * (Je - sk * phk) ** 2) * dx)
            worst = max(worst, dk / ((1 + k * k) / (N * delta ** 1.5)))
            offb = max(offb, np.sum(~B * phk ** 2) * dx / np.sqrt(delta))
            row.append(dk)
        table.append((N, row[0], row[4], row[8]))
    check("S5a trap in-bulk defect ||1_B(Jbar e_k - s_k phi_{N-1-k})|| <= 3(1+k^2)/(N delta^{3/2}), s_k=(-1)^{N-1-k}, delta=0.05, k<=8",
          worst <= 3, f"max ratio {worst:.2f}")
    check("S5b off-bulk mass ||1_{B^c} phi_{N-1-k}||^2 <= 2 delta^{1/2}", offb <= 2, f"max ratio {offb:.2f}")
    print("     (N, in-bulk defect k=0, k=4, k=8):", "; ".join(f"({n}, {d0:.2e}, {d4:.2e}, {d8:.2e})" for n, d0, d4, d8 in table))


def resid(spec_xy, spec_x, spec_y, Z2, fns):
    out = {}
    for name, (f, w) in fns.items():
        D = np.sum(f(spec_xy)) - np.sum(f(spec_x)) - np.sum(f(spec_y))
        out[name] = abs(D + 2 * w * Z2)
    return out


def H1(t):
    t = np.clip(t, 1e-300, 1 - 1e-16)
    return -t * np.log(t) - (1 - t) * np.log1p(-t)


THETA = 1.2
FNS = {"t^3-t": (lambda t: t ** 3 - t, -1.5),
       "g_1.2": (lambda t: np.log(1 + (np.exp(1j * THETA) - 1) * t), -THETA ** 2 / 2),
       "H1": (H1, np.pi ** 2 / 3),
       "H2": (lambda t: -np.log(t ** 2 + (1 - t) ** 2), np.pi ** 2 / 4)}


def s6_residuals():
    rows = {"chain": [], "trap": []}
    for L in (100, 200, 400, 800):
        j = np.arange(1, L + 1); nocc = int(round(0.4 * L))
        V = np.sqrt(2 / (L + 1)) * np.sin(np.outer(j, np.arange(1, nocc + 1)) * np.pi / (L + 1))
        P = V @ V.T
        acc = {k: [] for k in FNS}
        for sh in range(-3, 4):
            X = np.arange(int(0.15 * L) + sh, int(0.35 * L) + sh); Y = np.arange(int(0.6 * L) + sh, int(0.8 * L) + sh)
            XY = np.r_[X, Y]
            ev = lambda S: np.clip(np.linalg.eigvalsh(P[np.ix_(S, S)]), 0, 1)
            r = resid(ev(XY), ev(X), ev(Y), np.sum(P[np.ix_(X, Y)] ** 2), FNS)
            for k in FNS:
                acc[k].append(r[k])
        rows["chain"].append((L, {k: np.sqrt(np.mean(np.square(v))) for k, v in acc.items()}))
    for N in (40, 80, 160, 320):
        a = np.sqrt(2 * N); x = np.linspace(-1.3 * a, 1.3 * a, 40001); dx = x[1] - x[0]
        ph = hermite_functions(N - 1, x)
        acc = {k: [] for k in FNS}
        for sh in np.linspace(-0.02, 0.02, 5):
            Xm = (x > (-0.7 + sh) * a) & (x < (-0.2 + sh) * a); Ym = (x > (0.15 + sh) * a) & (x < (0.65 + sh) * a)
            CX = (ph * Xm) @ ph.T * dx; CY = (ph * Ym) @ ph.T * dx
            ev = lambda Cm: np.clip(np.linalg.eigvalsh(Cm), 0, 1)
            r = resid(ev(CX + CY), ev(CX), ev(CY), np.trace(CX @ CY), FNS)
            for k in FNS:
                acc[k].append(r[k])
        rows["trap"].append((N, {k: np.sqrt(np.mean(np.square(v))) for k, v in acc.items()}))
    for setting, rr in rows.items():
        ns = np.array([r[0] for r in rr])
        for k in FNS:
            vals = np.array([r[1][k] for r in rr])
            slope = np.polyfit(np.log(ns), np.log(vals), 1)[0]
            print(f"     {setting:5s} {k:6s} RMS residuals " + " ".join(f"{v:.2e}" for v in vals) + f"   fitted exponent {slope:.2f}")
            check(f"S6 {setting} {k}: residual decays (fitted exponent < -0.1)", slope < -0.1, f"{slope:.2f}")


def main():
    s1_duhamel(); s2_nuc(); s3_riesz(); s4_resolvent(); s5_trap_modes(); s6_residuals()
    print("ALL CHECKS PASSED" if not FAILS else "FAILED: " + "; ".join(FAILS))
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
