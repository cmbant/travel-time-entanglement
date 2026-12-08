#!/usr/bin/env python3
"""verify_w1_fcs_pi.py -- numerical checks for thm:fullcircle (a research note): counting statistics up to theta = pi.

chi_L(theta) = det(1 + (e^{i theta} - 1) C_L) against
  e^{i theta N}(LF)^{-b^2} G(1+b)G(1-b) [1 + zeta],  zeta = e^{-2 pi i N}(LF)^{-(1-2b)} Gamma(1-b)/Gamma(b),
N = Tr C_L, b = theta/(2 pi), with the additive error scaled by sigma = (LF)^{-b^2} G(1+b)G(1-b), as in part (ii).
  [0] identities: G(b)G(2-b) = G(1+b)G(1-b)Gamma(1-b)/Gamma(b) (so 1+zeta is the k=0,-1 Fisher-Hartwig pair);
      2G(1/2)G(3/2) = 2^{13/12} e^{1/4} A^{-3} = 1.2900...; |Gamma(1-b)/Gamma(b)| < 1 for 0 <= b < 1/2.
  [1] case (H): harmonic trap, N in {400, 800, 1600}, xi in {0.3, -0.6}, LF = 8N(1-xi^2)^{3/2}.
  [2] case (G): Hahn chain (al, be) = (0, 0), filling 0.3, prefix cuts f in {0.35, 0.5}, LF as in verify_w1_hahn.py.
  [3] exact model phase and centered product transfer, including a model occupation equal to 1/2.
Angles theta in {2.8, 3.0, 3.1, pi}.  Negative control: the Barnes form alone (Theorem thm:barnes, zeta dropped)
misses by about |zeta| ~ 0.3 at theta = 2.8 on every row.
"""
import time
import numpy as np
import mpmath as mp
from numpy.polynomial.legendre import leggauss
from scipy.linalg import eigh_tridiagonal
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.special import expit, loggamma

T0 = time.time()
ok_all = True
THS = (2.8, 3.0, 3.1, np.pi)


def check(name, cond):
    global ok_all
    ok_all &= bool(cond)
    print(f"  {'PASS' if cond else 'FAIL'}  {name}")


def logG2(b):
    return float(mp.log(mp.barnesg(1 + b) * mp.barnesg(1 - b)))


def pred(th, N, LF, with_zeta=True):
    b = th / (2 * np.pi)
    sig = LF ** (-b * b) * np.exp(logG2(b))
    z = np.exp(-2j * np.pi * N) * LF ** (-(1 - 2 * b)) * float(mp.gamma(1 - b) / mp.gamma(b)) if with_zeta else 0
    return np.exp(1j * th * N) * sig * (1 + z), sig


def row(lam, N, LF):
    """max over THS of |chi - pred|/sigma, and the Barnes-only error at theta = 2.8."""
    errs = []
    for th in THS:
        chi = np.prod(1 + (np.exp(1j * th) - 1) * lam)
        p, sig = pred(th, N, LF)
        errs.append(abs(chi - p) / sig)
    chi = np.prod(1 + (np.exp(2.8j) - 1) * lam)
    p0, sig = pred(2.8, N, LF, with_zeta=False)
    return max(errs), abs(chi - p0) / sig


print("[0] identities")
dev = max(abs(mp.barnesg(b) * mp.barnesg(2 - b) - mp.barnesg(1 + b) * mp.barnesg(1 - b) * mp.gamma(1 - b) / mp.gamma(b))
          for b in (0.1, 0.3, 0.45, 0.49))
check(f"G(b)G(2-b) = G(1+b)G(1-b)Gamma(1-b)/Gamma(b) (dev {float(dev):.1e})", dev < 1e-12)
c_pi = 2 * mp.barnesg(0.5) * mp.barnesg(1.5)
c_cl = mp.mpf(2) ** (mp.mpf(13) / 12) * mp.e ** 0.25 * mp.glaisher ** -3
check(f"2G(1/2)G(3/2) = 2^(13/12) e^(1/4) A^-3 = {float(c_pi):.6f}", abs(c_pi - c_cl) < 1e-12 and abs(c_pi - 1.2900) < 5e-5)
rat = [float(mp.rgamma(b) * mp.gamma(1 - b)) for b in np.linspace(0, 0.499, 200)]
check("0 <= Gamma(1-b)/Gamma(b) < 1 and increasing on [0, 1/2)", min(rat) >= 0 and max(rat) < 1 and np.all(np.diff(rat) > 0))

print("[1] case (H) harmonic trap: N xi frac(TrC) LF | max_theta |chi - pred|/sigma | Barnes-only at 2.8")


def phis(N, x):
    P = np.zeros((N, len(x)))
    ls = np.zeros(len(x))
    pm = np.ones(len(x)) * np.pi ** -0.25
    pc = np.sqrt(2) * x * pm
    base = -x * x / 2
    P[0] = pm * np.exp(base)
    P[1] = pc * np.exp(base)
    for n in range(2, N):
        pn = np.sqrt(2 / n) * x * pc - np.sqrt((n - 1) / n) * pm
        pm, pc = pc, pn
        big = np.abs(pc) > 1e100
        if big.any():
            f = np.where(big, 1e-100, 1.0)
            pm, pc = pm * f, pc * f
            ls = ls + np.where(big, 100 * np.log(10), 0.0)
        P[n] = pc * np.exp(base + ls)
    return P


def trap_lam(N, xi):
    x0 = xi * np.sqrt(2 * N)
    lo = -np.sqrt(2 * N) - 14
    t, w = leggauss(2 * N + 300)
    xs = (t + 1) / 2 * (x0 - lo) + lo
    P = phis(N, xs)
    C = (P * (w * (x0 - lo) / 2)) @ P.T
    return np.clip(np.linalg.eigvalsh(C), 0, 1), float(np.trace(C))


E, B = [], []
for xi in (0.3, -0.6):
    for N in (400, 800, 1600):
        lam, tr = trap_lam(N, xi)
        LF = 8 * N * (1 - xi ** 2) ** 1.5
        e, b0 = row(lam, tr, LF)
        E.append(e); B.append(b0)
        print(f"    N={N:5d} xi={xi:+.1f} {tr % 1:.3f} {LF:7.0f} | {e:.1e} | {b0:.3f}", flush=True)
check("trap: |chi - pred| <= 2e-3 sigma at all rows and angles", max(E) < 2e-3)
check("trap: Barnes form alone off by > 0.2 sigma at theta = 2.8 (negative control)", min(B) > 0.2)

print("[2] case (G) Hahn (0,0): N f frac(TrC) LF | max_theta |chi - pred|/sigma | Barnes-only at 2.8")


def hahn_P(N, frac=0.3):
    x = np.arange(0, N + 1.0)
    Bx = (x + 1) * (N - x)
    Dx = x * (N + 1 - x)
    d, o = (Bx + Dx) / N ** 2, np.sqrt(Bx[:-1] * Dx[1:]) / N ** 2
    wv, U = eigh_tridiagonal(d, o)
    nF = int(frac * (N + 1))
    return U[:, :nF] @ U[:, :nF].T, (wv[nF - 1] + wv[nF]) / 2


def LF_hahn(N, mu, n0):
    Dm = lambda t: mu * (4 * t * (1 - t) - mu)
    tm = (1 - np.sqrt(1 - mu)) / 2
    T = quad(lambda t: 1 / np.sqrt(Dm(t)), tm, 1 - tm, limit=400)[0]
    xc = (n0 - 0.5) / N
    tc = quad(lambda t: 1 / np.sqrt(Dm(t)), tm, xc, limit=400)[0] / T
    v = np.sqrt(Dm(xc))
    return 4 / np.pi * v / (2 * xc * (1 - xc)) * np.sin(np.pi * tc) * v * N * T


E, B = [], []
for N in (800, 1600):
    P, mu = hahn_P(N)
    for f in (0.35, 0.5):
        n0 = int(f * (N + 1))
        lam = np.clip(np.linalg.eigvalsh(P[:n0, :n0]), 0, 1)
        tr = float(np.trace(P[:n0, :n0]))
        LF = LF_hahn(N, mu, n0)
        e, b0 = row(lam, tr, LF)
        E.append(e); B.append(b0)
        print(f"    N={N:5d} f={f:.2f} {tr % 1:.3f} {LF:7.0f} | {e:.1e} | {b0:.3f}", flush=True)
check("Hahn: |chi - pred| <= 3e-3 sigma at all rows and angles", max(E) < 3e-3)
check("Hahn: Barnes form alone off by > 0.2 sigma at theta = 2.8 (negative control)", min(B) > 0.2)


def model_occupations(ell, phase_fraction):
    def phase(s):
        return np.pi * phase_fraction + ell * s - loggamma(0.5 + 1j * s).imag

    cutoff = ell
    first = int(np.ceil(phase(-cutoff) / np.pi))
    last = int(np.floor(phase(cutoff) / np.pi))
    levels = [
        0.0 if k == 0 and phase_fraction == 0 else
        brentq(lambda s: phase(s) - np.pi * k, -cutoff, cutoff)
        for k in range(first, last + 1)
    ]
    return np.r_[0.0, expit(-2 * np.pi * np.array(levels)), 1.0]


def centered_product(occupations, theta):
    return np.prod((1 + np.expm1(1j * theta) * occupations) * np.exp(-1j * theta * occupations))


print("[3] exact lattice and stability of the centered product at parity")
model_errors, bound_ratios = [], []
rng = np.random.default_rng(4)
for LF in (1e4, 1e8):
    ell = np.log(LF)
    for phase_fraction in (0.0, 1e-9, 0.27, 0.5):
        model = model_occupations(ell, phase_fraction)
        perturbed = np.clip(model + rng.normal(0, 0.002 / len(model), len(model)), 0, 1)
        nearest_half = np.argmin(abs(model - 0.5))
        perturbed[nearest_half] = model[nearest_half] + 1e-4
        epsilon = np.sum(abs(model - perturbed))
        for theta in (np.pi / 2, np.pi / 2 + 1e-9, np.pi - 1 / ell, np.pi - 1e-9, np.pi):
            prediction, scale = pred(theta, phase_fraction - 0.5, LF)
            model_product = centered_product(model, theta)
            model_errors.append(abs(model_product - prediction * np.exp(-1j * theta * (phase_fraction - 0.5))) / scale)
            safe_angle = min(theta, np.pi - 1 / ell)
            min_factor = np.cos(safe_angle / 2)
            envelope = abs(centered_product(model, safe_angle)) / min_factor
            bound = (2 + np.pi) * epsilon * np.exp(2 * epsilon / min_factor) * envelope
            error = abs(centered_product(perturbed, theta) - model_product)
            bound_ratios.append(error / bound)
        if phase_fraction == 0:
            check("at parity the exact half occupation gives a zero, and its perturbation lifts it",
                  abs(centered_product(model, np.pi)) < 1e-14
                  and abs(centered_product(perturbed, np.pi)) > 1e-8)
check("exact model: two-term formula on both sides of the contour switch and at parity", max(model_errors) < 0.005)
check("centered-product differences obey the telescoping bound at all tested angles", max(bound_ratios) <= 1)

print(f"\n{'ALL PASS' if ok_all else 'SOME FAIL'}  ({time.time() - T0:.0f} s)")
raise SystemExit(0 if ok_all else 1)
