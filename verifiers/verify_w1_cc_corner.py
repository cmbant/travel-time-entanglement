#!/usr/bin/env python3
"""Numerical checks for Lemma cc-corner of notes/continuum_cut.tex (the corner without exponential loss in x).

Numerical evidence only (the lemma is proved in the note); quartic well V = x^2/2 + x^4/4, E_F = 2, x0 = 0.55, as in verify_w1_cc_local.py.
  [1] (a): for x in [-10, 10] and rho in rho_* {1,2,4,8,16,64}, rho_* = 4(1+|x|): rho |arg(F - iF') - theta_0 - pi| / (1 + x^2) and
      rho | |(F,F')| / sqrt((1+e^{-2 pi x})/(pi rho)) - 1 | / (1 + x^2) stay below fixed constants (no e^{pi|x|}).
  [2] structure used in the proof: x = -mu <= -3: F >= 1 + mu rho and F' > 0 on [0, 2 mu], F'/F <= sqrt(8 mu/rho) + 4/rho;
      x >= 0: Q = F^2 + F'^2/(1 + 2x/rho) is nonincreasing with Q(0) = 1 (so |F| <= 1); inner zone [0, 1/(8(1+|x|))]: 0.64 <= F <= 1.36.
  [3] (b): true regular solution u of the quartic well (coordinate rho~ = k r(s), Cauchy data (u, u')) against F_x: the relative Cauchy error
      for rho in [rho_*, 40(1+|x|)] divided by hbar((1+|x|)^{10/3} + rho^2) stays below 0.3, and scales like hbar; barrier ratio w = u/F_x on [0, 2mu - mu^{1/3}].
  [4] (c): the singular solution zeta of the lemma (reduction of order from u on (0, rho_c], continued by the equation): L^2(0,3) norm and sup over [1/2,3] of |zeta| + |zeta'|.
"""
import os as _os_pin
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    _os_pin.environ[_v] = "1"
import time
import numpy as np
from scipy.integrate import solve_ivp, quad, cumulative_trapezoid, trapezoid
from scipy.optimize import brentq
from scipy.special import loggamma

T0 = time.time()
ok_all = True


def check(name, ok, detail=""):
    global ok_all
    ok_all &= bool(ok)
    print(f"  {'PASS' if ok else 'FAIL'}  {name}  {detail}")


def model(x, rhos):
    """Cauchy data (F, F') of (rho F')' + (rho + 2x) F = 0, F(0) = 1, at the increasing points rhos (series start at 1e-8)."""
    r0 = 1e-8
    a = [1.0, -2 * x]
    for k in range(1, 4):
        a.append(-(a[k - 1] + 2 * x * a[k]) / (k + 1) ** 2)
    F0 = sum(a[k] * r0 ** k for k in range(5)); Fp0 = sum(k * a[k] * r0 ** (k - 1) for k in range(1, 5))
    rhs = lambda r, y: [y[1], -(y[1] / r + (1 + 2 * x / r) * y[0])]
    sol = solve_ivp(rhs, [r0, rhos[-1]], [F0, Fp0], t_eval=rhos, rtol=1e-12, atol=1e-25, method='DOP853')
    assert sol.success
    return sol.y


# ---------------------------------------------------------------- the quartic well (code of verify_w1_cc_local.py, plus the coordinate rho~)
EF, x0 = 2.0, 0.55
V = lambda x: x ** 2 / 2 + x ** 4 / 4
Vp = lambda x: x + x ** 3
b = brentq(lambda x: V(x) - EF, 0, 5)
p = lambda x: np.sqrt(max(2 * (EF - V(x)), 0))


def tint(x):
    f = lambda u: b * np.sin(u) / np.sqrt(2 * (EF - V(-b * np.cos(u))))
    return quad(f, 0, np.arccos(-x / b), epsabs=1e-13, epsrel=1e-13, limit=200)[0]


om = np.pi / tint(b); tc = tint(x0); p0 = p(x0)
G0 = np.cos(om * tc); g1 = om * np.sin(om * tc) / p0
Gpp0 = (-om * np.sin(om * tc) / p0 * Vp(x0) - om ** 2 * G0) / p0 ** 2


def regular(hb, x, rho_grid, extra=None):
    """psi_x(x0 - s) with psi(x0) = 1 on the grid of rho~ = k r(s) (r the coordinate of Lemma cc-local, Step 2: d log r/ds = g1/g);
    returns rho~, u = psi, u' = d psi/d rho~ = g psi_s/(g1 rho~).  If extra = rho_c: also continue the real solution zeta of the lemma (c)."""
    k = p0 / hb; eps = 2 * hb * p0 * g1 * x

    def rhs(s, y):
        psi, w, t, g, lr = y[:5]; xx = x0 - s; pp2 = 2 * (EF - V(xx))
        Gp = -om * np.sin(om * t) / np.sqrt(pp2); Gpp = (Gp * Vp(xx) - om ** 2 * (G0 + g)) / pp2
        d = [w / g, -(Gpp / 2 + (g * pp2 + eps) / hb ** 2) * psi, -1 / np.sqrt(pp2), -Gp, g1 / g]
        if len(y) > 5:
            d += [y[6] / g, -(Gpp / 2 + (g * pp2 + eps) / hb ** 2) * y[5]]
        return d

    s0 = 1e-6 / k; b1 = -(eps / hb ** 2 + Gpp0 / 2) / g1
    y0 = [1 + b1 * s0, g1 * s0 * b1, tc - s0 / p0, g1 * s0 + Gpp0 / 2 * s0 ** 2, np.log(s0)]
    sg = np.asarray(rho_grid) / k
    sol = solve_ivp(rhs, [s0, sg[-1] * 1.0001], y0, t_eval=sg, rtol=1e-13, atol=1e-25, method='DOP853', dense_output=extra is not None)
    assert sol.success
    rt = k * np.exp(sol.y[4]); out = (rt, sol.y[0], sol.y[1] / (g1 * rt))
    if extra is None:
        return out
    # continuation of zeta past rho_c: zeta(rho_c) = 0, rho zeta'(rho_c) = -1/u(rho_c), i.e. g zeta_s = -g1/u(rho_c)
    sc = brentq(lambda s: sol.sol(s)[4] - np.log(extra / k), sg[0], sg[-1] * 1.0001)
    yc = sol.sol(sc)
    sg2 = np.linspace(sc, 3.0 * 1.05 / k, 3000)
    sol2 = solve_ivp(rhs, [sc, sg2[-1]], list(yc[:5]) + [0.0, -g1 / yc[0]], t_eval=sg2, rtol=1e-13, atol=1e-25, method='DOP853')
    assert sol2.success
    rt2 = k * np.exp(sol2.y[4])
    return out + (rt2, sol2.y[5], sol2.y[6] / (g1 * rt2))


XS = [-10, -8, -6, -4, -3, -2, -1, 0, 1, 2, 4, 6, 8, 10]

# ---------------------------------------------------------------- [1]
print("[1] (a): model phase and modulus beyond rho_* = 4(1+|x|), x in [-10, 10]")
wa = wm = 0.0
for x in XS + [-0.5, 0.5, 3, 7]:
    m = 1 + abs(x); rs = 4 * m * np.array([1, 2, 4, 8, 16, 64.])
    F, Fp = model(x, rs)
    th = rs + x * np.log(2 * rs) - loggamma(0.5 + 1j * x).imag + 3 * np.pi / 4 + np.pi
    err = np.angle(np.exp(1j * (np.angle(F - 1j * Fp) - th)))
    mod = np.hypot(F, Fp) / np.sqrt((1 + np.exp(-2 * np.pi * x)) / (np.pi * rs))
    wa = max(wa, np.max(abs(err) * rs / (1 + x ** 2))); wm = max(wm, np.max(abs(mod - 1) * rs / (1 + x ** 2)))
check("(a) phase and modulus", wa < 1.5 and wm < 1.0, f"max rho|angle err|/(1+x^2) = {wa:.3f}   max rho|mod/mod_0 - 1|/(1+x^2) = {wm:.3f}")

# ---------------------------------------------------------------- [2]
print("[2] structure of F_x used in the proof")
for x in (-10., -5., -3.):
    mu = -x; rho = np.linspace(1e-6, 2 * mu, 4000); F, Fp = model(x, rho)
    check(f"barrier x={x:+.0f}", F.min() >= 1 - 1e-9 and Fp.min() > 0 and np.min(F - 1 - mu * rho) >= -1e-9 and np.max(Fp / F - (np.sqrt(8 * mu / rho) + 4 / rho)) < 0,
          "F>=1, F'>0, F>=1+mu*rho, F'/F<=sqrt(8mu/rho)+4/rho on (0,2mu]")
for x in (0., 2., 10., 30.):
    rho = np.linspace(1e-5, 200, 40000); F, Fp = model(x, rho); Q = F ** 2 + Fp ** 2 / (1 + 2 * x / rho)
    check(f"monotone Q x={x:+.0f}", Q.max() <= 1 + 1e-9 and np.all(np.diff(Q) <= 1e-10) and abs(F).max() <= 1, f"max Q = {Q.max():.6f}, max|F| = {abs(F).max():.6f}")
ok = True
for x in XS:
    r1 = 1 / (8 * (1 + abs(x))); F, _ = model(x, np.linspace(1e-6, r1, 200)); ok &= 0.64 <= F.min() and F.max() <= 1.36
check("inner zone", ok, "0.64 <= F <= 1.36 on [0, 1/(8(1+|x|))], x in [-10,10]")

# ---------------------------------------------------------------- [3]
print("[3] (b): relative Cauchy error of the true regular solution against F_x (quartic well)")
res = {}
for hb in (1e-7, 1e-8):
    for x in (-10, -6, -3, -1, 0, 2, 5, 10):
        m = 1 + abs(x)
        rt, u, up = regular(hb, x, np.geomspace(1e-3, 40 * m, 2500))
        F, Fp = model(x, rt)
        rel = np.hypot(u - F, up - Fp) / np.hypot(F, Fp)
        res[(hb, x)] = (rt, rel, u, F)
worst = 0.0
for (hb, x), (rt, rel, u, F) in res.items():
    m = 1 + abs(x); sel = rt >= 4 * m
    worst = max(worst, np.max(rel[sel] / (hb * (m ** (10 / 3) + rt[sel] ** 2))))
check("(b) bound", worst < 0.3, f"max rel/(hbar(m^(10/3)+rho^2)) = {worst:.3f}  (m = 1+|x|, rho in [4m, 40m], hbar = 1e-7, 1e-8)")
sc = [np.interp(10 * (1 + abs(x)), res[(1e-8, x)][0], res[(1e-8, x)][1]) / np.interp(10 * (1 + abs(x)), res[(1e-7, x)][0], res[(1e-7, x)][1]) for x in (-10, -6, -3, -1, 0, 2, 5, 10)]
check("(b) scaling in hbar", all(0.05 < s < 0.2 for s in sc), "rel(1e-8)/rel(1e-7) at rho = 10m: " + " ".join(f"{s:.3f}" for s in sc))
wmax = 0.0
for x in (-10, -6, -3):
    mu = -x; rt, rel, u, F = res[(1e-7, x)]; sel = (rt <= 2 * mu - mu ** (1 / 3)) & (rt > 0.01)
    wmax = max(wmax, np.max(abs(u[sel] / F[sel] - 1)) / (1e-7 * mu ** 3))
check("barrier ratio w = u/F", wmax < 1.0, f"max |w - 1|/(hbar mu^3) over (0, 2mu - mu^(1/3)] = {wmax:.3f}   (hbar = 1e-7, x = -3, -6, -10)")

# ---------------------------------------------------------------- [4]
print("[4] (c): the singular solution zeta (reduction of order from u), L2(0,3) norm and sup over [1/2,3] of |zeta| + |zeta'|")
hb = 1e-6
for x in (-10, -6, -3, -2, -1, 0, 1, 2, 5, 10):
    m = 1 + abs(x); rc = 3.0 if x <= -3 else 1 / (8 * m)
    k = p0 / hb
    rt, u, up, rt2, z2, zp2 = regular(hb, x, np.geomspace(1e-4 * rc, rc, 4000), extra=rc)
    cum = np.concatenate([[0], cumulative_trapezoid(1 / u ** 2, np.log(rt))])
    z1 = u * (cum[-1] - cum); zp1 = (up / u) * z1 - 1 / (rt * u)          # zeta = u int_rho^{rho_c} d sigma/(sigma u^2)
    rr = np.concatenate([rt, rt2]) if x > -3 else rt
    zz = np.concatenate([z1, z2]) if x > -3 else z1
    pp = np.concatenate([zp1, zp2]) if x > -3 else zp1
    msk = rr <= 3; L2 = np.sqrt(trapezoid(zz[msk] ** 2, rr[msk])); m13 = (rr >= 0.5) & (rr <= 3); sup = np.max(abs(zz[m13]) + abs(pp[m13]))
    lim_L2, lim_sup = (1.0, 0.5) if x <= -3 else (60 * m ** 0.75, 120 * m ** 0.5)
    check(f"x={x:+3d}", L2 <= lim_L2 and sup <= lim_sup, f"||zeta||_L2(0,3) = {L2:.3f}  sup_[1/2,3](|zeta|+|zeta'|) = {sup:.4f}   (limits {lim_L2:.2f}, {lim_sup:.2f})")

print(f"\n{'ALL PASS' if ok_all else 'SOME FAILED'}   ({time.time() - T0:.0f} s)")
raise SystemExit(0 if ok_all else 1)
