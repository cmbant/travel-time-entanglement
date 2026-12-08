#!/usr/bin/env python3
"""Numerical checks for sec:cl-schmidt of notes/counting_ldp.tex (optimal Schmidt truncation; thm:cl-trunc, thm:cl-trunc2).

Numerical evidence only; the theorems are proved in the note from (R), (M).
  [1] the integrals behind (R), (M): (1/2pi^2) int_0^1 log(v^q+(1-v)^q)/(v(1-v)) dv = (1/q - q)/12, (1/2pi^2) int_0^1 log^2((1-v)/v) dv = 1/6,
      and the logit form (1/pi) int pi^2 s^2/cosh^2(pi s) ds = 1/6.
  [2] the Legendre transform: sup_{t<1} [t u - Lambda(t)], Lambda(t) = ((1-t)^{-1} - (1-t))/12, against I(u) = (sqrt(12u-1)-1)^2/12;
      I(1/12 + 3 beta^2) = 3(beta - 1/6)^2, I''(1/6) = 6, and Sigma(u) = inf_q [q u + (1/q - q)/12] = sqrt((u - 1/12)/3).
  [3] homogeneous chain at half filling, block of n sites (two cuts), n = 32, 128, 512: the exact Schmidt spectrum as a histogram in
      H = -log p (counts and probability per bin, by convolution over the modes of C). Checks the two finite inequalities of the proof of
      thm:cl-trunc2 and its Berry-Esseen step, and prints W(e^{S_1 + z sigma}) - Phi(z): at these sizes sigma^2 < 3, and the convergence
      W -> Phi(z), at rate (log sigma)/sigma, is not visible (W exceeds Phi(z) by about 0.4).
"""
import os as _os_pin
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    _os_pin.environ[_v] = "1"
import time
import numpy as np
from mpmath import mp, mpf, quad, log, pi, cosh, inf
from scipy.optimize import minimize_scalar
from scipy.stats import norm

T0 = time.time()
ok_all = True


def check(name, ok, detail=""):
    global ok_all
    ok_all &= bool(ok)
    print(f"  {'PASS' if ok else 'FAIL'}  {name}  {detail}")


print("[1] integrals behind (R) and (M)")
mp.dps = 30
errs = []
for q in (mpf('0.5'), mpf(2), mpf(3), mpf(7)):
    val = quad(lambda v: log(v ** q + (1 - v) ** q) / (v * (1 - v)), [0, mpf('0.001'), mpf('0.5'), mpf('0.999'), 1]) / (2 * pi ** 2)
    errs.append(abs(val - (1 / q - q) / 12))
check("Renyi coefficient (1/q - q)/12, q in {0.5, 2, 3, 7}", max(errs) < 1e-12, f"max err = {float(max(errs)):.1e}")
cap = quad(lambda v: log((1 - v) / v) ** 2, [0, mpf('0.5'), 1]) / (2 * pi ** 2)
capl = quad(lambda s: pi ** 2 * s ** 2 / cosh(pi * s) ** 2, [-inf, 0, inf]) / pi
check("capacity coefficient 1/6 (d e^2), in lambda and in the logit", abs(cap - mpf(1) / 6) < 1e-15 and abs(capl - mpf(1) / 6) < 1e-15,
      f"{float(cap):.15f}, {float(capl):.15f}")

print("[2] Legendre transform, counting exponent, consistency")
Lam = lambda t: ((1 - t) ** -1 - (1 - t)) / 12
I = lambda u: (np.sqrt(12 * u - 1) - 1) ** 2 / 12
us = np.linspace(1 / 12 + 1e-3, 1.2, 60)
eI = max(abs(-minimize_scalar(lambda t: -(t * u - Lam(t)), bounds=(-60, 1 - 1e-9), method='bounded',
                              options={'xatol': 1e-12}).fun - I(u)) for u in us)
check("sup_{t<1}[t u - Lambda(t)] = (sqrt(12u-1)-1)^2/12", eI < 1e-7, f"max err = {eI:.1e}")
bs = np.linspace(0, 0.6, 31)
eb = max(abs(I(1 / 12 + 3 * b * b) - 3 * (b - 1 / 6) ** 2) for b in bs)
h = 1e-4
I2 = (I(1 / 6 + h) - 2 * I(1 / 6) + I(1 / 6 - h)) / h ** 2
check("I(1/12 + 3 beta^2) = 3(beta - 1/6)^2 and I''(1/6) = 6 (= 1/Var(H/sqrt(l)))", eb < 1e-13 and abs(I2 - 6) < 1e-5,
      f"max err = {eb:.1e}, I'' = {I2:.6f}")
eS = max(abs(minimize_scalar(lambda q: q * u + (1 / q - q) / 12, bounds=(1e-6, 50), method='bounded',
                             options={'xatol': 1e-12}).fun - np.sqrt((u - 1 / 12) / 3)) for u in us)
check("Sigma(u) = inf_q [q u + (1/q - q)/12] = sqrt((u - 1/12)/3)", eS < 1e-7, f"max err = {eS:.1e}")

print("[3] homogeneous chain, half filling, block of n sites: exact retained weight vs Phi(z)")


def spectrum_hist(lam, hb, Hmax):
    nb = int(Hmax / hb) + 2
    cnt = np.zeros(nb); mass = np.zeros(nb); cnt[0] = 1.0; mass[0] = 1.0
    for l in lam:
        new_c = np.zeros(nb); new_m = np.zeros(nb)
        for p in (l, 1 - l):
            if p <= 0:
                continue
            k = int(round(-np.log(p) / hb))
            if k >= nb:
                continue
            new_c[k:] += cnt[:nb - k]; new_m[k:] += p * mass[:nb - k]
        cnt, mass = new_c, new_m
    return cnt, mass


res = {}
for n in (32, 128, 512):
    i = np.arange(n); dlt = i[:, None] - i[None, :]
    with np.errstate(divide='ignore', invalid='ignore'):
        C = np.where(dlt == 0, 0.5, np.sin(np.pi * dlt / 2) / (np.pi * dlt))
    lam = np.clip(np.linalg.eigvalsh(C), 0, 1)
    lam = lam[(lam > 1e-300) & (lam < 1 - 1e-16)]
    d = lam * (1 - lam); e = np.log((1 - lam) / lam)
    S1 = float(np.sum(-lam * np.log(lam) - (1 - lam) * np.log1p(-lam)))
    sig = float(np.sqrt(np.sum(d * e * e)))
    hb = 2e-3
    cnt, mass = spectrum_hist(lam, hb, S1 + 9 * sig + 5)
    ccnt = np.cumsum(cnt); cmass = np.cumsum(mass)
    third = float(np.sum(d * np.abs(e) ** 3 * (lam ** 2 + (1 - lam) ** 2)))
    Hc = np.arange(len(cnt)) * hb

    def W_of(logD):                                        # retained weight of the D largest Schmidt values (bins of equal weight)
        k = int(np.searchsorted(ccnt, np.exp(logD)))
        prev_c = ccnt[k - 1] if k > 0 else 0.0
        prev_m = cmass[k - 1] if k > 0 else 0.0
        return prev_m + (np.exp(logD) - prev_c) / cnt[k] * mass[k]

    def P_le(x):                                           # Pr{H <= x}
        k = int(np.floor(x / hb + 0.5))
        return cmass[min(max(k, 0), len(cmass) - 1)] if k >= 0 else 0.0

    row = []; ineq = True; be = 0.0
    for z in np.linspace(-2, 2, 17):
        logD = S1 + z * sig
        W = W_of(logD)
        lo = P_le(logD - 2 * hb)                           # Pr{H <= log D} (bin rounding margin)
        hi = P_le(logD + np.log(sig) + 2 * hb) + 1 / sig   # Pr{H <= log D + log sigma} + D e^{-x}
        ineq &= (lo <= W + 1e-12) and (W <= hi + 1e-12)
        be = max(be, abs(P_le(S1 + z * sig) - norm.cdf(z)))
        if z in (-1.0, 0.0, 1.0):
            row.append(W - norm.cdf(z))
    res[n] = (row, ineq, be, 0.56 * third / sig ** 3)
    print(f"    n={n:4d}  S_1={S1:.4f}  sigma^2={sig**2:.4f}  sup_z|Pr(H<=S_1+z sigma)-Phi(z)|={be:.3f} (Berry-Esseen bound {res[n][3]:.3f})"
          f"  W - Phi(z) at z=-1,0,1: " + "  ".join(f"{r:+.3f}" for r in row))
check("exact sandwich Pr{H<=log D} <= W(D) <= Pr{H<=log D+log sigma} + 1/sigma (the two facts of the proof), z in [-2,2], all n",
      all(res[n][1] for n in res))
check("Berry-Esseen step: sup_z |Pr{H <= S_1 + z sigma} - Phi(z)| <= 0.56 sum E|X_j|^3 / sigma^3, all n",
      all(res[n][2] <= res[n][3] for n in res), "  ".join(f"{res[n][2]:.3f}<={res[n][3]:.3f}" for n in res))

print(f"\n{'ALL PASS' if ok_all else 'SOME FAIL'}   ({time.time() - T0:.0f} s)")
raise SystemExit(0 if ok_all else 1)
