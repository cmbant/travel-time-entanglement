#!/usr/bin/env python3
"""Checks for Lemma lem:arcidentity (a research note, app:arc): P_arc = (1+exp(2 pi J))^{-1} = f(-2J).

Blocks
  A  exact algebra (SymPy; exact radicals, no floats)
     A1 d/dt log G equals (c+2xs-t)/(1-2ct+t^2): the ODE behind the recurrence
        (n+1)p_{n+1}-[(2n+1)c+2xs]p_n+n p_{n-1}=0, i.e. the Jacobi data (eq:MP);
     A2 e^{i phi}B-e^{-i phi}A = 2i sin(phi)(1-st): the two-variable
        orthonormality identity;
     A3 [P_arc,J]=0 entrywise (boundary row n=0 included), phi in six exact
        angles, 0<=n,m<=9; and the generic-k trigonometric identity.  The
        commutation is a cross-check; the proof in the note does not use it.
  B  numerics (mpmath)
     B1 Gram matrix of p_0..p_6 in L^2(w_phi) is the identity;
     B2 two-variable identity  int G(x,s)G(x,t) w dx = 1/(1-st), complex s,t;
     B3 entrywise <e_n,P_arc e_m> = int f(-2x) p_n p_m w dx  (operator identity);
     B4 pointwise: the arc integral (1/2pi) int_arc e^{in th}G(x,e^{-i th}) dth
        (= the row sum, Abel step) equals p_n(x)/(1+e^{2 pi x});
     B5 monodromy ratio across the cut = -e^{-2 pi x} on both rays;
     B6 raw partial row sums to M=10^6 (float64) approach p_n/(1+e^{2 pi x})
        at the M^{-1/2} rate; sqrt(m) |v_m| stays below the Darboux amplitude.
  C  NEGATIVE regressions: f(+2J), the complementary orientation 1-P_arc, a
     mismatched arc angle, and Meixner-Pollaczek order 1 all fail B3 by O(1).
"""
import sys
import numpy as np
import sympy as sp
from mpmath import (mp, mpf, mpc, quad, exp, cosh, sin, cos, pi, sqrt, inf,
                    power, log, fabs)

mp.dps = 25
FAILS = []


def check(name, ok, detail=""):
    print(("PASS " if ok else "FAIL ") + name + (("  " + detail) if detail else ""))
    if not ok:
        FAILS.append(name)


# ---------------------------------------------------------------- A: exact
x, t, s_, u = sp.symbols("x t s u")
c = (u + 1 / u) / 2
sn = (u - 1 / u) / (2 * sp.I)
logG = (-sp.Rational(1, 2) + sp.I * x) * sp.log(1 - u * t) \
    + (-sp.Rational(1, 2) - sp.I * x) * sp.log(1 - t / u)
dlog = sp.diff(logG, t)
check("A1 dlogG/dt = (c+2xs-t)/(1-2ct+t^2)",
      sp.simplify(dlog - (c + 2 * x * sn - t) / (1 - 2 * c * t + t ** 2)) == 0)
A = (1 - u * s_) * (1 - u * t)
B = (1 - s_ / u) * (1 - t / u)
check("A2 e^{i phi}B - e^{-i phi}A = 2i sin(phi)(1-st)",
      sp.simplify(u * B - A / u - 2 * sp.I * sn * (1 - s_ * t)) == 0)


def Pent(n, m, ph):
    k = n - m
    return 1 - ph / sp.pi if k == 0 else -sp.sin(ph * k) / (sp.pi * k)


def comm_entry(n, m, ph):
    a = lambda j: sp.Rational(j + 1, 1) / (2 * sp.sin(ph))      # a_{-1}=0 automatically
    b = lambda j: -(j + sp.Rational(1, 2)) * sp.cot(ph)
    PJ = Pent(n, m, ph) * b(m) + a(m) * Pent(n, m + 1, ph) \
        + (a(m - 1) * Pent(n, m - 1, ph) if m >= 1 else 0)
    JP = Pent(n, m, ph) * b(n) + a(n) * Pent(n + 1, m, ph) \
        + (a(n - 1) * Pent(n - 1, m, ph) if n >= 1 else 0)
    return PJ - JP


bad = 0
for ph in [sp.pi / 6, sp.pi / 4, sp.pi / 3, sp.pi / 2, 2 * sp.pi / 3, 5 * sp.pi / 6]:
    for n in range(10):
        for m in range(10):
            if sp.simplify(comm_entry(n, m, ph)) != 0:
                bad += 1
check("A3a [P_arc,J] entries = 0, 6 exact angles, 0<=n,m<=9 (n=0 row included)", bad == 0, f"bad={bad}")
ph, k = sp.symbols("phi k")
gen = sp.expand_trig(sp.sin(ph * (k + 1)) + sp.sin(ph * (k - 1)) - 2 * sp.cos(ph) * sp.sin(ph * k))
check("A3b generic identity sin(phi(k+1))+sin(phi(k-1)) = 2cos(phi) sin(phi k)", sp.simplify(gen) == 0)

# ---------------------------------------------------------------- B: numerics


def plist(xx, phi, N, lam=mpf(1) / 2):
    """orthonormal MP polynomials: lam=1/2 -> p_n; lam=1 -> P_n/sqrt(n+1)"""
    sn_, cs_ = sin(phi), cos(phi)
    P = [mpf(1), 2 * (xx * sn_ + lam * cs_)]
    for n in range(1, N):
        P.append((2 * (xx * sn_ + (n + lam) * cs_) * P[n] - (n + 2 * lam - 1) * P[n - 1]) / (n + 1))
    if lam == 1:
        P = [P[n] / sqrt(n + 1) for n in range(len(P))]
    return P[:N]


def wgt(xx, phi, lam=mpf(1) / 2):
    if lam == mpf(1) / 2:
        return sin(phi) * exp((2 * phi - pi) * xx) / cosh(pi * xx)      # |Gamma(1/2+ix)|^2=pi/cosh(pi x)
    # lam=1: probability weight 4 sin^2(phi)/(2 pi) e^{(2phi-pi)x} pi x/sinh(pi x)
    return 2 * sin(phi) ** 2 * exp((2 * phi - pi) * xx) * (xx / mp.sinh(pi * xx) if xx != 0 else 1 / pi)


def Parc(n, m, phi):
    return 1 - phi / pi if n == m else -sin(phi * (n - m)) / (pi * (n - m))


def G(xx, phi, tt):
    return power(1 - exp(1j * phi) * tt, mpc(-0.5, xx)) * power(1 - exp(-1j * phi) * tt, mpc(-0.5, -xx))


def integ(fun):
    return quad(fun, [-inf, -8, -2, 0, 2, 8, inf])


def entry(n, m, phi, filt, lam=mpf(1) / 2):
    N = max(n, m) + 1
    return integ(lambda xx: wgt(xx, phi, lam) * (lambda q: q[n] * q[m])(plist(xx, phi, N, lam)) * filt(xx))


PHIS = [mpf("0.4"), mpf("1.1"), mpf("2.5")]
NMAX = 7
dev1 = 0
for phi in PHIS:
    for n in range(NMAX):
        for m in range(n, NMAX):
            dev1 = max(dev1, abs(entry(n, m, phi, lambda xx: 1) - (1 if n == m else 0)))
check("B1 Gram matrix of p_0..p_6 = identity (phi=0.4,1.1,2.5)", dev1 < mpf("1e-18"), f"max dev {mp.nstr(dev1, 3)}")

dev2 = 0
for phi in PHIS:
    for (sv, tv) in [(mpc("0.1", "0.05"), mpc("-0.07", "0.08")), (mpc("0.15", 0), mpc("0.1", "-0.1"))]:
        lhs = integ(lambda xx: G(xx, phi, sv) * G(xx, phi, tv) * wgt(xx, phi))
        dev2 = max(dev2, abs(lhs - 1 / (1 - sv * tv)))
check("B2 int G(x,s)G(x,t) w dx = 1/(1-st)", dev2 < mpf("1e-15"), f"max dev {mp.nstr(dev2, 3)}")

fm = lambda xx: 1 / (1 + exp(2 * pi * xx))
dev3 = 0
for phi in PHIS:
    for n in range(NMAX):
        for m in range(n, NMAX):
            dev3 = max(dev3, abs(entry(n, m, phi, fm) - Parc(n, m, phi)))
check("B3 <e_n,P_arc e_m> = int (1+e^{2 pi x})^{-1} p_n p_m w dx, phi=0.4,1.1,2.5, 0<=n<=m<=6",
      dev3 < mpf("1e-18"), f"max dev {mp.nstr(dev3, 3)}")

mp.dps = 20
dev4 = 0
for phi in [mpf("0.4"), mpf("1.1"), mpf("2.5")]:
    for xx in [mpf("-2.1"), mpf("0.3"), mpf("1.7")]:
        pl = plist(xx, phi, 4)
        for n in range(3):
            I = quad(lambda th: exp(1j * n * th) * G(xx, phi, exp(-1j * th)), [phi, pi, 2 * pi - phi]) / (2 * pi)
            ref = pl[n] / (1 + exp(2 * pi * xx))
            dev4 = max(dev4, abs(I - ref) / max(abs(ref), mpf("1e-300")))
check("B4 arc integral = p_n(x)/(1+e^{2 pi x}) (relative), 3 phi, 3 x, n=0,1,2", dev4 < mpf("1e-7"),
      f"max rel dev {mp.nstr(dev4, 3)}")

dev5 = 0
eps = mpf("1e-12")
for phi in [mpf("0.4"), mpf("1.1")]:
    for xx in [mpf("-0.8"), mpf("0.9")]:
        r = mpf("1.7")
        for sgn in (1, -1):                      # ray at angle sgn*phi
            t1 = r * exp(sgn * 1j * (phi - eps))      # side facing the sector containing 1
            t2 = r * exp(sgn * 1j * (phi + eps))      # side facing the sector containing -1
            dev5 = max(dev5, abs(G(xx, phi, t2) / G(xx, phi, t1) - (-exp(-2 * pi * xx))))
check("B5 G(side facing -1)/G(side facing 1) = -e^{-2 pi x} on both cut rays", dev5 < mpf("1e-9"),
      f"max dev {mp.nstr(dev5, 3)}")

# B6 raw partial sums in float64
M = 10 ** 6
worst, amp_ok = 0.0, True
for phi_f, xx_f in [(1.1, 0.3), (1.1, -0.4), (0.7, 0.8), (2.0, -0.2)]:
    sph, cph = np.sin(phi_f), np.cos(phi_f)
    p = np.empty(M)
    p[0], p[1] = 1.0, cph + 2 * xx_f * sph
    for n in range(1, M - 1):
        p[n + 1] = (((2 * n + 1) * cph + 2 * xx_f * sph) * p[n] - n * p[n - 1]) / (n + 1)
    mm = np.arange(M)
    for n in (0, 1):
        k = n - mm
        kern = np.where(k == 0, 1 - phi_f / np.pi, -np.sin(phi_f * k) / (np.pi * np.where(k == 0, 1, k)))
        S = np.cumsum(kern * p)
        avg = S[M // 2:].mean()                                   # damps the 2*phi oscillation
        ref = p[n] / (1 + np.exp(2 * np.pi * xx_f))
        worst = max(worst, abs(avg - ref))
    wf = np.sin(phi_f) * np.exp((2 * phi_f - np.pi) * xx_f) / np.cosh(np.pi * xx_f)
    ampl = np.max(np.sqrt(mm[10 ** 4:]) * np.abs(p[10 ** 4:])) * np.sqrt(wf)
    amp_ok = amp_ok and ampl <= np.sqrt(2 / np.pi) * 1.01
check("B6a raw partial row sums (n=0,1; M=1e6, averaged over M/2..M) within 2e-2 of p_n/(1+e^{2 pi x})",
      worst < 2e-2, f"max dev {worst:.2e}")
check("B6b sqrt(m)|v_m| <= sqrt(2/pi)(1+1%) for m>=1e4 (Darboux amplitude; O(m^{-1/2}) decay)", amp_ok)

# ---------------------------------------------------------------- C: negatives
mp.dps = 20
ph0 = mpf("1.1")
trip = [(n, m) for n in range(3) for m in range(n, 3)]
miss1 = max(abs(entry(n, m, ph0, lambda xx: 1 / (1 + exp(-2 * pi * xx))) - Parc(n, m, ph0)) for n, m in trip)
check("NEG C1 f(+2J) = (1+e^{-2 pi J})^{-1} (= 1-P_arc) fails B3", miss1 > mpf("0.05"),
      f"max miss {mp.nstr(miss1, 3)} (B3 tolerance 1e-18)")
miss2 = max(abs(entry(n, m, ph0, fm) - Parc(n, m, ph0 + mpf("0.3"))) for n, m in trip)
check("NEG C2 arc angle phi+0.3 against the angle-phi Jacobi operator fails B3", miss2 > mpf("0.02"),
      f"max miss {mp.nstr(miss2, 3)}")
miss3 = max(abs(entry(n, m, ph0, fm, lam=mpf(1)) - Parc(n, m, ph0)) for n, m in trip)
check("NEG C3 MP order 1 (orthonormal P_n^{(1)}/sqrt(n+1), its weight) fails B3", miss3 > mpf("0.02"),
      f"max miss {mp.nstr(miss3, 3)}")
g1 = max(abs(entry(n, m, ph0, lambda xx: 1, lam=mpf(1)) - (1 if n == m else 0)) for n, m in trip)
check("NEG C3' (control) the order-1 family is itself orthonormal, so C3 is a genuine failure of the identity",
      g1 < mpf("1e-15"), f"Gram dev {mp.nstr(g1, 3)}")

print()
print("ALL CHECKS PASSED" if not FAILS else "FAILED: " + ", ".join(FAILS))
sys.exit(1 if FAILS else 0)
