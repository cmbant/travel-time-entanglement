#!/usr/bin/env python3
"""Checks for notes/counting_ldp.tex (exponential moments, cumulants and large deviations of N_A).

  [1] exact identities: int_0^1 h_w(u)/(u(1-u)) du = w^2/2 for complex w = t + i theta (|theta| < pi), h_w(u) = log(1+(e^w-1)u) - wu;
      the even part int_0^1 log(1+4 sinh^2(t/2) u(1-u))/(u(1-u)) du = t^2.
  [2] the constant of Prop. cl-mod off the unit circle: c(w) = -(1/pi) int h_w(nu(2 pi s)) Re psi(1/2+is) ds = log[G(1+iw/2pi) G(1-iw/2pi)]
      for real and complex w (analytic continuation of thm:BG), and the Taylor series of log G(1+z)G(1-z) (cumulant values).
  [3] numerical evidence (case (G), open homogeneous chain, cut at L/4, N = L/2 - 1): kappa_4 -> -3 zeta(3)/(4 pi^4), kappa_3 -> 0,
      and (log E e^{tY} - t^2 l/4pi^2) -> log G G at t = 1.5, with l = log(LF) fitted out by comparing two L (the slope is t^2/4pi^2).
"""
import numpy as np
import mpmath as mp

mp.mp.dps = 30
ok_all = True


def check(name, ok, detail=""):
    global ok_all
    ok_all &= bool(ok)
    print(f"  {'PASS' if ok else 'FAIL'}  {name}  {detail}")


def h(w, u):
    return mp.log(1 + (mp.e ** w - 1) * u) - w * u


print("[1] model integrals")
for w in (mp.mpf('0.3'), mp.mpf('2.5'), mp.mpf('-1.7'), mp.mpc('0.4', '1.2'), mp.mpc(-1, '2.8')):
    v = mp.quad(lambda u: h(w, u) / (u * (1 - u)), [0, 0.5, 1])
    check(f"w={mp.nstr(w,3)}", abs(v - w ** 2 / 2) < 1e-20, f"|int - w^2/2| = {mp.nstr(abs(v - w**2/2), 3)}")
for t in (mp.mpf('0.5'), mp.mpf(3)):
    v = mp.quad(lambda u: mp.log(1 + 4 * mp.sinh(t / 2) ** 2 * u * (1 - u)) / (u * (1 - u)), [0, 0.5, 1])
    check(f"even part t={t}", abs(v - t ** 2) < 1e-20, f"|int - t^2| = {mp.nstr(abs(v - t**2), 3)}")

print("[2] the constant c(w) against Barnes G, and the cumulant series")
mp.mp.dps = 20
def hnu(w, s):   # h_w(nu(2 pi s)) in the stable logit form of the proof of Prop. cl-mod
    x = 2 * mp.pi * s
    return mp.log(mp.e ** x + mp.e ** w) - mp.log(1 + mp.e ** x) - w / (1 + mp.e ** x)


for w in (mp.mpf(1), mp.mpf(-2), mp.mpf('3.5'), mp.mpf(5), mp.mpc('0.7', '1.5'), mp.mpc('-1.2', '2.5')):
    c = -mp.quad(lambda s: hnu(w, s) * mp.re(mp.digamma(0.5 + 1j * s)), mp.linspace(-30, 30, 61)) / mp.pi
    z = 1j * w / (2 * mp.pi)
    g = mp.log(mp.barnesg(1 + z) * mp.barnesg(1 - z))
    check(f"c(w) w={mp.nstr(w,3)}", abs(c - g) < 1e-10, f"c = {mp.nstr(c,10)}, log GG = {mp.nstr(g,10)}")
for z in (0.2j, 0.45j, 0.3):
    lhs = mp.log(mp.barnesg(1 + z) * mp.barnesg(1 - z))
    rhs = -(1 + mp.euler) * z ** 2 - mp.nsum(lambda m: mp.zeta(2 * m - 1) * z ** (2 * m) / m, [2, mp.inf])
    check(f"series z={mp.nstr(z,3)}", abs(lhs - rhs) < 1e-15, f"diff {mp.nstr(abs(lhs-rhs),3)}")
k4 = -3 * mp.zeta(3) / (4 * mp.pi ** 4); k6 = 15 * mp.zeta(5) / (4 * mp.pi ** 6)
k = lambda m: (-1) ** (m + 1) * mp.factorial(2 * m) * mp.zeta(2 * m - 1) / (m * (2 * mp.pi) ** (2 * m))
check("kappa_4, kappa_6 formulas", abs(k(2) - k4) < 1e-25 and abs(k(3) - k6) < 1e-25, f"kappa_4 = {mp.nstr(k4,10)}, kappa_6 = {mp.nstr(k6,10)}")

print("[3] open homogeneous chain, cut at L/4, N = L/2 - 1 (numerical evidence)")
t = 1.5
rows = []
for L in (200, 800, 3200):
    H = np.diag(-np.ones(L - 1), 1); H = H + H.T
    _, v = np.linalg.eigh(H); N = L // 2 - 1
    P = v[:, :N] @ v[:, :N].T
    lam = np.linalg.eigvalsh(P[:L // 4, :L // 4]); d = lam * (1 - lam)
    k3 = float((d * (1 - 2 * lam)).sum()); k4n = float((d * (1 - 6 * d)).sum())
    logM = float(np.sum(np.log1p((np.exp(t) - 1) * lam) - t * lam)); k2 = float(d.sum())
    rows.append((L, k3, k4n, logM, k2))
    print(f"  L={L:5d}  kappa_3={k3:+.5f}  kappa_4={k4n:+.6f}  log M(1.5)={logM:.5f}  kappa_2={k2:.5f}")
check("kappa_4 -> -3 zeta(3)/(4 pi^4)", abs(rows[-1][2] - float(k4)) < 1e-5 and abs(rows[-1][2] - float(k4)) < abs(rows[0][2] - float(k4)),
      f"error {abs(rows[-1][2]-float(k4)):.1e} at L=3200 (was {abs(rows[0][2]-float(k4)):.1e} at L=200)")
check("kappa_3 -> 0", abs(rows[-1][1]) < abs(rows[1][1]) < abs(rows[0][1]), "")
# eliminate ell with kappa_2 = (ell + 1 + gamma)/(2 pi^2): log M - t^2 (2 pi^2 kappa_2 - 1 - gamma)/(4 pi^2) -> log G G(t)
z = 1j * t / (2 * mp.pi); gg = float(mp.re(mp.log(mp.barnesg(1 + z) * mp.barnesg(1 - z))))
res = [r[3] - t ** 2 * (2 * np.pi ** 2 * r[4] - 1 - float(mp.euler)) / (4 * np.pi ** 2) for r in rows]
check("constant of log M(t) at t=1.5 -> log G G", abs(res[-1] - gg) < 2e-3 and abs(res[-1] - gg) < abs(res[0] - gg),
      f"{', '.join(f'{x:.5f}' for x in res)} vs {gg:.5f}")
print(f"\n{'ALL PASS' if ok_all else 'SOME FAILED'}")
raise SystemExit(0 if ok_all else 1)
