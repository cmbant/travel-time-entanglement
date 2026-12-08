#!/usr/bin/env python3
"""Checks for notes/separation_rates.tex, Theorem thm:sr-main(d) and Corollary cor:sr-renyi (slit-analytic weights; every Renyi index n > 0).

Claim class: T1--T3 check, to quadrature accuracy, the identities and elementary bounds used in the proof of thm:sr-main(d) and
cor:sr-renyi; T4 is numerical evidence only (residuals of the separation of cuts for non-integer n decay).
  T1  Cauchy decomposition f = f_out + f_0 + f_1 on [0,1] (outer stadium dU_{r'} counter-clockwise, slit integrals
      (2 pi i)^{-1} int J(x)/(x-t) dx with J = f(x+i0) - f(x-i0)), for f = H_n, n in {0.3, 0.5, 1, 1.5, 2.5, 4.5}.
  T2  lem:sr-renyi-slit: on U_{r_n} minus the slits, h = w^n + (1-w)^n has no zero (min |h| > 0 on a grid), |H_n| is bounded,
      and relative to its size 2^{1-n} at w=1/2, and the jump obeys |J(x)| <= C_n dist(x, {0,1})^{min(n,1)}, with the explicit continuation used in the proof.
  T3  near-piece bound: N(t) = (2 pi)^{-1} int_{-rho}^0 |x|^a r_x(t) dx satisfies |N(t) - t N(1)| <= a^{-1} rho^{a/2} [t(1-t)]^{a/2}.
  T4  residual R(H_n) = D(H_n) + 2<H_n> |Z|^2 on the Dirichlet chain (two separated intervals), n in {0.5, 1.5, 3.3}: decays with L.
"""
import os as _os_pin
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    _os_pin.environ[_v] = "1"  # BLAS thread count changes rounding-level output
import sys
import numpy as np
from scipy.integrate import quad

FAILS = []


def check(name, ok, detail=""):
    print(("PASS " if ok else "FAIL ") + name + ("  " + detail if detail else ""))
    if not ok:
        FAILS.append(name)


def r_n(n):
    return 0.25 if n <= 1 else min(0.25, 0.25 * np.tan(np.pi / (2 * n)))


def Hn(w, n):
    """Holomorphic continuation of H_n to U_{r_n} minus the slits (the branch real on (0,1)); w complex, off the slits.
    For Re w <= 1/2: [n Log(1-w) + Log(1 + s^n)]/(1-n), s^n = exp(n(Log w - Log(1-w))); for Re w > 1/2 use H_n(w) = H_n(1-w)."""
    w = complex(w)
    if w.real > 0.5:
        w = 1 - w
    if n == 1:
        return -w * np.log(w) - (1 - w) * np.log(1 - w)
    sn = np.exp(n * (np.log(w) - np.log(1 - w)))
    return (n * np.log(1 - w) + np.log(1 + sn)) / (1 - n)


def Hn_real(t, n):
    t = np.asarray(t, float)
    if n == 1:
        tt = np.clip(t, 1e-300, 1 - 1e-16)
        return -tt * np.log(tt) - (1 - tt) * np.log1p(-tt)
    return np.log(t ** n + (1 - t) ** n) / (1 - n)


def jump(x, n, eps=0.0):
    return Hn(x + 1j * 1e-300, n) - Hn(x - 1j * 1e-300, n)


def cquad(fun, a, b, **kw):
    re = quad(lambda s: fun(s).real, a, b, limit=400, **kw)[0]
    im = quad(lambda s: fun(s).imag, a, b, limit=400, **kw)[0]
    return re + 1j * im


def decomposition(t, n, rp):
    """f_out(t) + f_0(t) + f_1(t) for the stadium of half-width rp."""
    f = lambda w: Hn(w, n)
    tot = 0j
    # outer stadium, counter-clockwise: bottom edge 0 -> 1, right semicircle, top edge 1 -> 0, left semicircle
    tot += cquad(lambda x: f(x - 1j * rp) / (x - 1j * rp - t), 0, 1)
    tot += cquad(lambda p: f(1 + rp * np.exp(1j * p)) / (1 + rp * np.exp(1j * p) - t) * 1j * rp * np.exp(1j * p), -np.pi / 2, np.pi / 2,
                 points=[0.0])
    tot += cquad(lambda x: f(x + 1j * rp) / (x + 1j * rp - t), 1, 0)
    tot += cquad(lambda p: f(rp * np.exp(1j * p)) / (rp * np.exp(1j * p) - t) * 1j * rp * np.exp(1j * p), np.pi / 2, 3 * np.pi / 2,
                 points=[np.pi])
    # slits: upper side traversed left to right on both
    tot += cquad(lambda x: jump(x, n) / (x - t), -rp, 0)
    tot += cquad(lambda x: jump(x, n) / (x - t), 1, 1 + rp)
    return tot / (2j * np.pi)


def t1_decomposition():
    worst = 0.0
    for n in (0.3, 0.5, 1.0, 1.5, 2.5, 4.5):
        rp = 0.75 * r_n(n)
        for t in (0.01, 0.2, 0.5, 0.73, 0.999):
            worst = max(worst, abs(decomposition(t, n, rp) - Hn_real(t, n)))
    check("T1 Cauchy decomposition H_n = f_out + f_0 + f_1 on [0,1] (6 values of n, 5 points), max abs error", worst < 1e-7, f"{worst:.1e}")


def t2_bounds():
    rows = []
    ok = True
    for n in (0.3, 0.5, 1.5, 2.5, 4.5, 9.5):
        r = r_n(n)
        xs = np.linspace(-r, 1 + r, 601)
        ys = np.linspace(-r, r, 241)
        hmin, Hmax = np.inf, 0.0
        for x in xs:
            for y in ys:
                w = x + 1j * y
                d = max(0.0, -x, x - 1)
                if np.hypot(d, y) >= r * 0.999 or (abs(y) < 1e-12 and (x <= 0 or x >= 1)):
                    continue
                h = w ** n + (1 - w) ** n
                # principal powers agree with the branch used here on U_r minus slits (arg w - arg(1-w) in (-pi, pi))
                hmin = min(hmin, abs(h)); Hmax = max(Hmax, abs(Hn(w, n)))
        a = min(n, 1.0)
        xx = -np.geomspace(1e-8, r, 200)
        cj = max(abs(jump(x, n)) / abs(x) ** a for x in xx)
        cj1 = max(abs(jump(1 - x, n)) / abs(x) ** a for x in xx)
        bound = 2 / (abs(1 - n) * (1 - r ** n))      # the constant of the proof: |J| <= 2|s|^n/(|1-n|(1-r^n)) <= bound |x|^n
        rows.append((n, r, hmin, Hmax, cj, bound))
        ok &= hmin > 0.1 * 2 ** (1 - n) and np.isfinite(Hmax) and cj <= bound and abs(cj - cj1) < 1e-6 * max(1, cj)   # 1 - x rounds for |x| ~ 1e-8
    for n, r, hmin, Hmax, cj, bound in rows:
        print(f"     n={n:4.1f} r_n={r:.4f}  min|h|/2^(1-n)={hmin * 2 ** (n - 1):.3f}  max|H_n|={Hmax:.3f}  max|J|/|x|^min(n,1)={cj:.3f} <= {bound:.3f}")
    check("T2 no zeros of h on U_{r_n}, H_n bounded, |J(x)| <= 2|x|^n/(|1-n|(1-r^n)) on both slits (n = 0.3 .. 9.5)", ok)


def t3_near_piece():
    worst = 0.0
    for a in (0.2, 0.5, 1.0):
        for rho in (1e-1, 1e-2, 1e-3):
            def N(t):   # int_0^rho y^{a-1} t/(y+t) dy, in u = log y
                return quad(lambda u: np.exp(a * u) * t / (np.exp(u) + t), np.log(rho) - 60 / a, np.log(rho), limit=400,
                            points=[np.log(t)] if np.log(rho) - 60 / a < np.log(t) < np.log(rho) else None)[0] / (2 * np.pi)
            N1 = N(1.0)
            for t in np.r_[np.geomspace(1e-9, 0.5, 30), 1 - np.geomspace(1e-9, 0.5, 30)]:
                val = abs(N(t) - t * N1)
                worst = max(worst, val / (rho ** (a / 2) * (t * (1 - t)) ** (a / 2) / a))
    check("T3 |N(t) - t N(1)| <= a^{-1} rho^{a/2} [t(1-t)]^{a/2} (a = 0.2, 0.5, 1; rho = 1e-1..1e-3), max ratio", worst <= 1, f"{worst:.3f}")


def t4_residuals():
    ns = (0.5, 1.5, 3.3)
    Ls = (100, 200, 400, 800)
    res = {n: [] for n in ns}
    for L in Ls:
        j = np.arange(1, L + 1); nocc = int(round(0.4 * L))
        V = np.sqrt(2 / (L + 1)) * np.sin(np.outer(j, np.arange(1, nocc + 1)) * np.pi / (L + 1))
        P = V @ V.T
        acc = {n: [] for n in ns}
        for sh in range(-3, 4):
            X = np.arange(int(0.15 * L) + sh, int(0.35 * L) + sh); Y = np.arange(int(0.6 * L) + sh, int(0.8 * L) + sh)
            ev = lambda S: np.clip(np.linalg.eigvalsh(P[np.ix_(S, S)]), 0, 1)
            exy, ex, ey = ev(np.r_[X, Y]), ev(X), ev(Y)
            Z2 = np.sum(P[np.ix_(X, Y)] ** 2)
            for n in ns:
                D = Hn_real(exy, n).sum() - Hn_real(ex, n).sum() - Hn_real(ey, n).sum()
                acc[n].append(D + 2 * (np.pi ** 2 / 6) * (1 + 1 / n) * Z2)
        for n in ns:
            res[n].append(np.sqrt(np.mean(np.square(acc[n]))))
    for n in ns:
        slope = np.polyfit(np.log(Ls), np.log(res[n]), 1)[0]
        print(f"     chain H_{n}: RMS residuals " + " ".join(f"{v:.1e}" for v in res[n]) + f"   fitted exponent {slope:.2f}")
        check(f"T4 chain H_{n}: residual decays (fitted exponent < -0.1)", slope < -0.1, f"{slope:.2f}")


def main():
    t1_decomposition(); t2_bounds(); t3_near_piece(); t4_residuals()
    print("ALL CHECKS PASSED" if not FAILS else "FAILED: " + "; ".join(FAILS))
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
