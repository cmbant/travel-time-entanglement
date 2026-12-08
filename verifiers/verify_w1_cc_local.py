#!/usr/bin/env python3
"""Checks for Lemma cc-local of notes/continuum_cut.tex (the local profile and the singular solution at the cut).

  [1] exact identities of Step 1 (mpmath): H(rho) = int_1^{1+i inf} e^{i rho xi} m dxi solves (rho H')' + (rho + 2x) H = 0,
      F_x = H_{-1} - H_1 (H_{-1} the contour from -1), the Wronskian rho (F H' - F' H) = w_H = -i e^{-pi x} cosh(pi x)/pi, and
      |H| rho^{1/2} <= e^{2 pi |x|} on rho >= 1.
  [2] numerical evidence for the error of (a): for V = x^2/2 + x^4/4, E_F = 2, x0 = 0.55, the solution of (T - Omega x) psi = 0
      regular at x0 with psi(x0) = 1 (integrated from the Frobenius start) against F_x on rho = k s <= 0.3 hbar^{-1/2}:
      max |psi - F_x| / (hbar (1 + rho)^{3/2}) does not grow as hbar decreases
      (the scaling hbar rho^{3/2} of (a); the range grows like hbar^{-1/2}) and below e^{7 pi |x|}.
"""
import os as _os_pin
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    _os_pin.environ[_v] = "1"
import time
import numpy as np
import mpmath as mp
from scipy.integrate import solve_ivp, quad
from scipy.optimize import brentq

T0 = time.time()
ok_all = True


def check(name, ok, detail=""):
    global ok_all
    ok_all &= bool(ok)
    print(f"  {'PASS' if ok else 'FAIL'}  {name}  {detail}")


# ---------------------------------------------------------------- [1]
print("[1] Step 1: the second model solution H")
mp.mp.dps = 25


def H(x, rho, sgn=1):
    al = mp.mpc(-0.5, x); be = mp.conj(al); c = mp.cosh(mp.pi * x) / mp.pi
    if sgn == 1:   # xi = 1 + i tau: 1 + xi = 2 + i tau, 1 - xi = -i tau
        f = lambda tau: 1j * mp.exp(1j * rho * (1 + 1j * tau)) * (2 + 1j * tau) ** al * (-1j * tau) ** be
    else:          # xi = -1 + i tau
        f = lambda tau: 1j * mp.exp(1j * rho * (-1 + 1j * tau)) * (1j * tau) ** al * (2 - 1j * tau) ** be
    return c * mp.quad(f, [0, 1, 10, mp.inf])


def F(x, rho):
    return mp.exp(-1j * rho) * mp.hyp1f1(mp.mpc(0.5, x), 1, 2j * rho)


for x in (-1.3, 0.0, 0.8, 2.0):
    e_split = max(abs(H(x, r, -1) - H(x, r, 1) - F(x, r)) for r in (0.7, 5.0))
    rho = mp.mpf(3)
    h = lambda r: H(x, r)
    ode = abs(rho * mp.diff(h, rho, 2) + mp.diff(h, rho) + (rho + 2 * x) * h(rho))
    w = rho * (F(x, rho) * mp.diff(h, rho) - mp.diff(lambda r: F(x, r), rho) * h(rho))
    wH = -1j * mp.exp(-mp.pi * x) * mp.cosh(mp.pi * x) / mp.pi
    bnd = max(float(abs(H(x, r)) * mp.sqrt(r)) for r in (1, 10, 100)) / float(mp.exp(2 * mp.pi * abs(x)))
    check(f"x={x:+.1f}", e_split < 1e-12 and ode < 1e-10 and abs(w - wH) < 1e-10 and bnd <= 1,
          f"|H_-1 - H_1 - F|={float(e_split):.1e}  ODE res={float(ode):.1e}  |w - w_H|={float(abs(w - wH)):.1e}  "
          f"max |H| rho^1/2 e^(-2pi|x|)={bnd:.3f}")

# ---------------------------------------------------------------- [2]
print("[2] (a): the regular solution against F_x (quartic well)")
EF, x0 = 2.0, 0.55
V = lambda x: x ** 2 / 2 + x ** 4 / 4
Vp = lambda x: x + x ** 3
b = brentq(lambda x: V(x) - EF, 0, 5)
p = lambda x: np.sqrt(max(2 * (EF - V(x)), 0))


def tint(x):  # time from the left turning point, y = -b cos u
    f = lambda u: b * np.sin(u) / np.sqrt(2 * (EF - V(-b * np.cos(u))))
    return quad(f, 0, np.arccos(-x / b), epsabs=1e-13, epsrel=1e-13, limit=200)[0]


om = np.pi / tint(b); tc = tint(x0); p0 = p(x0)
G0 = np.cos(om * tc); g1 = om * np.sin(om * tc) / p0
Gpp0 = (-om * np.sin(om * tc) / p0 * Vp(x0) - om ** 2 * G0) / p0 ** 2


def regular(hb, x, rhomax, npts):
    k = p0 / hb; eps = 2 * hb * p0 * g1 * x

    def rhs(s, y):  # s = x0 - xx; state psi, w = g psi_s, t, g ; (g psi_s)_s + [g_ss/2 + (g p^2 + eps)/hb^2] psi = 0
        psi, w, t, g = y; xx = x0 - s; pp2 = 2 * (EF - V(xx))
        Gp = -om * np.sin(om * t) / np.sqrt(pp2)
        Gpp = (Gp * Vp(xx) - om ** 2 * (G0 + g)) / pp2
        return [w / g, -(Gpp / 2 + (g * pp2 + eps) / hb ** 2) * psi, -1 / np.sqrt(pp2), -Gp]

    s0 = 1e-6 / k
    b1 = -(eps / hb ** 2 + Gpp0 / 2) / g1          # Frobenius: psi = 1 + b1 s + ...
    y0 = [1 + b1 * s0, g1 * s0 * b1, tc - s0 / p0, g1 * s0 + Gpp0 / 2 * s0 ** 2]
    rho = np.linspace(0, rhomax, npts + 1)[1:]
    sol = solve_ivp(rhs, [s0, rhomax / k], y0, t_eval=rho / k, rtol=1e-13, atol=1e-15, method='DOP853')
    assert sol.success
    return rho, sol.y[0]


for x in (0.0, 1.0, -1.0, 2.0, -2.0, -3.0):
    ratios = []
    for hb in (1e-4, 1e-5):
        rho, psi = regular(hb, x, 0.3 * hb ** -0.5, 300)
        Fv = np.array([float(F(x, r).real) for r in rho])
        ratios.append(np.max(np.abs(psi - Fv) / (hb * (1 + rho) ** 1.5)))
    check(f"x={x:+.1f}", ratios[1] < 1.5 * ratios[0] and max(ratios) < np.exp(7 * np.pi * abs(x)),
          f"max|psi-F_x|/(hbar(1+rho)^1.5) at hbar=1e-4, 1e-5: {ratios[0]:.3f}, {ratios[1]:.3f};  / e^(pi|x|): {ratios[1]/np.exp(np.pi*abs(x)):.4f}")

print(f"\n{'ALL PASS' if ok_all else 'SOME FAILED'}   ({time.time() - T0:.0f} s)")
raise SystemExit(0 if ok_all else 1)
