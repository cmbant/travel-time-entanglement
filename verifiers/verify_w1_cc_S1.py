#!/usr/bin/env python3
"""Checks for Lemma cc-S1 of notes/continuum_cut.tex ((S1): the Sturm phase of the block operator T_A).

Setting: V = x^2/2 + x^4/4, E_F = 2, x0 = 0.55 (so a = -sqrt2, B = pi tau_c = 0.643 pi), cut at y* = x0 - 0.3.  Everything is an ODE
integration (DOP853, rtol 1e-12); no eigenvalue solve.  beta_A = arg Z[sqrt(g) psi_x] with psi_x the regular solution integrated from the
Frobenius start at the cut, beta_B = arg Z[phi_B] with phi_B integrated from the forbidden region at y = a - 0.3 (the decaying data
excite only a solution that decays forward), Z = p*^(1/2) phi + i hbar p*^(-1/2) phi' at y*, Theta = beta_A - beta_B.
  [1] the Coulomb phase (eq. S1-coul): angle of (F_x, -F_x') against rho + x log 2 rho - argGamma(1/2+ix) + 3pi/4 + pi, times rho, bounded by 4(1+x^2).
  [2] Theta is strictly increasing and Theta - Theta(0) - G_0 is small (hbar = 4e-3, step 0.2 in x on [-2,2]; hbar = 1e-3 on x = -2..2,
      identity mod 2 pi); the error decreases at least like hbar^(1/3) (the proved rate; the observed one is about hbar(1+x^2)).
  [3] recessive side (eq. S1-B): |beta_B(x) - beta_B(0) + p0 g1 I* x| <= hbar (1+|x|)^2, with p0 g1 I* in closed form.
  [4] corner and Liouville--Green zone at hbar = 1e-3: the three error terms of Steps 2-3 separately (e_2: zone I against the Coulomb phase;
      e_2b: from (u,u') to Z; e_3: LG propagation to y*), and the matched sum  D = [beta_A(x)-beta_A(0)] - [x log 2R1 - argGamma]
      - p0 g1 x int_{y*}^{y1} dy/(g p)  (Coulomb leading phase + first-order LG), for R1 = 6, 10, 16: D <= (1+x^2)/R1 + hbar R1^2.
Numerical evidence for the statements of the lemma (the lemma is proved in the note); the lemma's own bound is much weaker than what is observed.
"""
import os as _os_pin
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    _os_pin.environ[_v] = "1"
import time
import numpy as np
import mpmath as mp
from numpy.polynomial import chebyshev as Ch
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

T0 = time.time()
ok_all = True


def check(name, ok, detail=""):
    global ok_all
    ok_all &= bool(ok)
    print(f"  {'PASS' if ok else 'FAIL'}  {name}  {detail}")


def wrap(d):
    return (d + np.pi) % (2 * np.pi) - np.pi


mp.mp.dps = 25
EF, x0 = 2.0, 0.55
V = lambda x: x ** 2 / 2 + x ** 4 / 4
Vp = lambda x: x + x ** 3
b = brentq(lambda x: V(x) - EF, 0, 5)
a = -b
p2 = lambda y: 2 * (EF - V(y))
GLx, GLw = np.polynomial.legendre.leggauss(60)
GLx, GLw = (GLx + 1) / 2, GLw / 2
Wf = lambda y: -(y + a) * (0.5 + (y * y + a * a) / 4)          # E_F - V = (y - a) W, W > 0 on (-inf, b)


def tt(y):   # signed travel time from the turning point a (imaginary time -> negative for y < a)
    ya = y - a
    return np.sign(ya) * np.sqrt(2 * abs(ya)) * np.sum(GLw / np.sqrt(Wf(a + ya * GLx ** 2)))


T = tt(b)
om = np.pi / T


def Gfun(y):    # G = cos(om t) continued as cosh beyond a (entire function of om^2 u)
    z = om ** 2 * (y - a) * 2 * np.sum(GLw / np.sqrt(Wf(a + (y - a) * GLx ** 2))) ** 2
    return np.cos(np.sqrt(z)) if z > 0 else np.cosh(np.sqrt(-z))


yL, yR, n = a - 0.3, x0 + 1e-9, 80
nodes = np.cos(np.pi * (np.arange(n) + 0.5) / n)
cG = Ch.chebfit(nodes, [Gfun((yR - yL) / 2 * t + (yR + yL) / 2) for t in nodes], n - 1)
cGp = Ch.chebder(cG) * 2 / (yR - yL)
Gc = lambda y: Ch.chebval((2 * y - (yR + yL)) / (yR - yL), cG)
Gpc = lambda y: Ch.chebval((2 * y - (yR + yL)) / (yR - yL), cGp)
tc = tt(x0)
p0 = np.sqrt(p2(x0))
Bc = om * tc
G0, g1 = np.cos(Bc), om * np.sin(Bc) / p0
Gpp0 = (-om * np.sin(Bc) / p0 * Vp(x0) - om ** 2 * G0) / p0 ** 2
argG = lambda x: float(mp.im(mp.loggamma(mp.mpc(0.5, x))))
LF = lambda hb: 4 * p0 ** 2 * T * np.sin(Bc) / (np.pi * hb)
G0f = lambda x, hb: x * np.log(LF(hb)) - argG(x)
sstar = 0.3
ystar = x0 - sstar
pst = np.sqrt(p2(ystar))
pI = lambda A: np.log(np.sin((Bc + A) / 2) / np.sin((Bc - A) / 2))   # p0 g1 int_a^y dy/(g p), A = om t(y)
print(f"a={a:.4f}  T={T:.4f}  om={om:.4f}  p0={p0:.4f}  g1={g1:.4f}  B/pi={Bc / np.pi:.4f}  p0 g1 I* = {pI(om * tt(ystar)):.5f}")


def cut_rhs(hb, x):
    eps = 2 * hb * p0 * g1 * x

    def rhs(s, y):   # state psi, w = g psi_s, t, g, r  with  (g psi_s)_s + [g_ss/2 + (g p^2 + eps)/hbar^2] psi = 0, r' = r g1/g
        psi, w, t, g, r = y[:5]
        xx = x0 - s
        pp2 = p2(xx)
        Gp = -om * np.sin(om * t) / np.sqrt(pp2)
        Gpp = (Gp * Vp(xx) - om ** 2 * (G0 + g)) / pp2
        return [w / g, -(Gpp / 2 + (g * pp2 + eps) / hb ** 2) * psi, -1 / np.sqrt(pp2), -Gp, r * g1 / g]
    k = p0 / hb
    s0 = 1e-6 / k
    b1 = -(eps / hb ** 2 + Gpp0 / 2) / g1                                   # Frobenius start psi = 1 + b1 s
    return rhs, [1 + b1 * s0, g1 * s0 * b1, tc - s0 / p0, g1 * s0 + Gpp0 / 2 * s0 ** 2, s0], s0, eps


def Zangle(hb, phi, dphi, ps):
    return np.arctan2(hb * dphi / np.sqrt(ps), np.sqrt(ps) * phi)


def phi_from_state(psi, w, g, gy):    # phi = sqrt(g) psi,  phi' = g'/(2 sqrt g) psi - sqrt(g) psi_s  (' = d/dy, psi_s = w/g)
    return np.sqrt(g) * psi, gy / (2 * np.sqrt(g)) * psi - np.sqrt(g) * w / g


def beta_A(hb, x):
    rhs, y0, s0, _ = cut_rhs(hb, x)
    sol = solve_ivp(rhs, [s0, sstar], y0, rtol=1e-12, atol=1e-14, method='DOP853')
    psi, w, t, g, r = sol.y[:, -1]
    phi, dphi = phi_from_state(psi, w, g, -om * np.sin(om * t) / pst)
    return Zangle(hb, phi, dphi, pst)


def beta_B(hb, x):
    eps = 2 * hb * p0 * g1 * x

    def Q(y):
        g, gp = Gc(y) - G0, Gpc(y)
        return p2(y) + eps / g + hb ** 2 * gp ** 2 / (4 * g ** 2)
    sol = solve_ivp(lambda y, u: [u[1], -Q(y) * u[0] / hb ** 2], [yL, ystar], [1.0, np.sqrt(-Q(yL)) / hb],
                    rtol=1e-12, atol=1e-300, method='DOP853')
    return Zangle(hb, sol.y[0, -1], sol.y[1, -1], pst)


def corner(hb, x, R1):
    """state at kr(s1) = R1 (zone I -> II), then LG integral L = int_{y*}^{y1} sqrt(Q) dy/hbar and beta at y*."""
    k = p0 / hb
    rhs, y0, s0, eps = cut_rhs(hb, x)
    ev = lambda s, y: k * y[4] - R1
    ev.terminal, ev.direction = True, 1
    sol = solve_ivp(rhs, [s0, sstar], y0, rtol=1e-12, atol=1e-14, method='DOP853', events=ev)
    s1, yy = sol.t_events[0][0], sol.y_events[0][0]
    psi, w, t, g, r = yy
    u, urho = psi, (w / g) / (k * r * g1 / g)                              # u and u' in rho~ = k r(s)
    th0 = R1 + x * np.log(2 * R1) - argG(x) + 3 * np.pi / 4
    e2 = wrap(np.arctan2(-urho, u) - (th0 + np.pi))                        # zone I against the Coulomb phase
    ps1 = np.sqrt(p2(x0 - s1))
    phi, dphi = phi_from_state(psi, w, g, -om * np.sin(om * t) / ps1)
    bet1 = Zangle(hb, phi, dphi, ps1)
    e2b = wrap(bet1 - np.arctan2(-urho, u))                                # (u, -u') -> Z at y1

    def rhs2(s, y):
        d = rhs(s, y[:5])
        Q = p2(x0 - s) + eps / y[3] + hb ** 2 * d[3] ** 2 / (4 * y[3] ** 2)
        return d + [np.sqrt(Q) / hb]
    s2 = solve_ivp(rhs2, [s1, sstar], list(yy) + [0.0], rtol=1e-12, atol=1e-14, method='DOP853').y[:, -1]
    phi, dphi = phi_from_state(s2[0], s2[1], s2[3], -om * np.sin(om * s2[2]) / pst)
    bets = Zangle(hb, phi, dphi, pst)
    e3 = wrap(bets - bet1 - s2[5])                                         # Liouville--Green propagation
    return dict(s1=s1, e2=e2, e2b=e2b, e3=e3, bets=bets, L=s2[5], t1=om * tt(x0 - s1))


# ---------------------------------------------------------------- [1]
print("[1] Coulomb phase of F_x (eq. S1-coul)")
F = lambda x, r: (mp.exp(-1j * r) * mp.hyp1f1(mp.mpc(0.5, x), 1, 2j * r)).real
for x in (0.0, 1.0, -1.0, 2.0, -2.0):
    errs = []
    for rho in (10, 40, 160):
        f, fp = F(x, rho), mp.diff(lambda r: F(x, r), rho)
        th0 = rho + x * np.log(2 * rho) - argG(x) + 3 * np.pi / 4
        errs.append(abs(wrap(float(mp.atan2(-fp, f)) - (th0 + np.pi))) * rho)
    check(f"x={x:+.0f}", max(errs) <= 4 * (1 + x * x), f"rho*|angle error| at rho=10,40,160: " + ", ".join(f"{e:.2f}" for e in errs))

# ---------------------------------------------------------------- [2], [3]
print("[2], [3] exact Theta, its monotonicity, the identity with G_0, and the recessive side")
res = {}
for hb, xs, unwrap in ((4e-3, np.round(np.arange(-2, 2.01, 0.2), 10), True), (1e-3, np.array([-2., -1., 0., 1., 2.]), False)):
    bA = np.array([beta_A(hb, x) for x in xs])
    bB = np.array([beta_B(hb, x) for x in xs])
    i0 = int(np.argmin(abs(xs)))
    g0 = np.array([G0f(x, hb) for x in xs])
    if unwrap:
        bA, bB = np.unwrap(bA), np.unwrap(bB)
        Th = bA - bB
        mono = bool(np.all(np.diff(Th) > 0))
        err = (Th - Th[i0]) - g0
        check(f"hbar={hb:g}: Theta strictly increasing on {len(xs)} points (Theta' about {np.diff(Th).mean() / 0.2:.2f}; G_0' = {np.log(LF(hb)):.2f} - Re psi)", mono)
    else:
        err = np.array([wrap((bA[i] - bB[i]) - (bA[i0] - bB[i0]) - g0[i]) for i in range(len(xs))])
    lin = pI(om * tt(ystar))
    dB = np.array([wrap(bB[i] - bB[i0] + lin * xs[i]) for i in range(len(xs))])
    emax = np.max(abs(err))
    res[hb] = {float(x): abs(e) for x, e in zip(xs, err)}
    check(f"hbar={hb:g}: max |Theta - Theta(0) - G_0| = {emax:.2e} <= hbar^(1/3) = {hb ** (1 / 3):.2e}", emax <= hb ** (1 / 3),
          f"(max over |x|<=1: {np.max(abs(err[abs(xs) <= 1])):.1e}; hbar(1+x^2) at |x|=2: {hb * 5:.1e})")
    check(f"hbar={hb:g}: recessive side |beta_B(x)-beta_B(0)+p0 g1 I* x| <= hbar(1+|x|)^2", np.all(abs(dB) <= hb * (1 + abs(xs)) ** 2),
          f"max ratio {np.max(abs(dB) / (hb * (1 + abs(xs)) ** 2)):.2f}")
common = [-2.0, -1.0, 1.0, 2.0]
sup = {h: max(res[h][x] for x in common) for h in res}
check("sup error over x = -2,-1,1,2 decreases at least like hbar^(1/3) (factor 4^(1/3) = 1.59) from hbar = 4e-3 to 1e-3",
      sup[4e-3] / sup[1e-3] >= 4 ** (1 / 3), f"sup errors {sup[4e-3]:.1e}, {sup[1e-3]:.1e}, ratio {sup[4e-3] / sup[1e-3]:.1f} (hbar^1: 4)")

# ---------------------------------------------------------------- [4]
print("[4] corner and Liouville--Green zone, hbar = 1e-3")
hb = 1e-3
for R1 in (6.0, 10.0, 16.0):
    z0 = corner(hb, 0.0, R1)
    rows, ok = [], True
    for x in (-2.0, -1.0, 1.0, 2.0):
        z = corner(hb, x, R1)
        t1, ts = z0['t1'], om * tt(ystar)
        lin = np.log(np.sin((Bc + t1) / 2) * np.sin((Bc - ts) / 2) / (np.sin((Bc - t1) / 2) * np.sin((Bc + ts) / 2)))   # p0 g1 int_{y*}^{y1}
        D = wrap(z['bets'] - z0['bets'] - (x * np.log(2 * R1) - argG(x)) - lin * x)
        bnd = (1 + x * x) / R1 + hb * R1 ** 2
        ok &= abs(D) <= bnd and abs(z['e2']) <= 2 * bnd and abs(z['e2b']) <= 0.1 and abs(z['e3']) <= 0.1
        rows.append(f"x={x:+.0f}: e2={z['e2']:+.1e} e2b={z['e2b']:+.1e} e3={z['e3']:+.1e} D={D:+.1e}")
    check(f"R1={R1:g} (s1 = {z0['s1']:.4f})", ok, "; ".join(rows))

print(f"\n{'ALL PASS' if ok_all else 'SOME FAILED'}   ({time.time() - T0:.0f} s)")
raise SystemExit(0 if ok_all else 1)
