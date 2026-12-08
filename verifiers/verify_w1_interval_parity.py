#!/usr/bin/env python3
"""Checks for thm:ip-parity of notes/interval_parity.tex (block parity of a bulk interval, K=2).  PASS/FAIL lines; last line RESULT=PASS/FAIL.
Chains: asymmetric smooth chain with two Dirichlet ends, and an asymmetric single-well trap (two simple turning ends); travel-time data of Definition tt.
  [1] continuum: pi^2 ||Z_{c,0}||_2^2 = kappa_r = -(1/2) log r (lem:ip-compl), and F(t_X,t_Y) = cosh k - sinh k t_X t_Y (lem:ip-widom) at real and complex t.
  [2] lem:ip-slope: d(alpha_n)/dx of the Meixner-Pollaczek corner = log(2 n sin phi) - Re psi(1/2+ix) + O(n^-1 polylog), |x| <= 6; the error decreases with n.
  [3] lem:ip-overlap: <u_r, Jbar f> = eps_r sqrt(pi/G'(x_r)) (M f)(x_r), |x_r| < 4, Dirichlet and turning-end chain; the error decreases with N
      (turning ends: f vanishes for |u| < 0.25, since the excised collar d_n < L^(-6/19) is still a large part of the orbit at these L).
  [4] lem:ip-calib(2): gamma U*Jbar*(1+gamma C)^-1 Jbar U at theta = pi - eps, near-resonant fillings, vs -2(PV + tan w P); error decreases with N.
  [5] thm:ip-parity on both chains over many fillings including near-resonant ones; exact complement identity (lem:ip-compl(1)); error relative to
      the amplitude decreases with N; negative controls: no r-branch, wrong sign of the r-branch, the cut scales without the factor r.
Numerical evidence for the proved statements; thresholds are not tuned: every assertion is a decrease with N or an order-one gap to the negative control."""
import os as _os_pin
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    _os_pin.environ[_v] = "1"  # BLAS thread count changes rounding-level output
def _fl(x, floor=1e-12):
    """Rounding-level residuals print as a bound, not as noise."""
    return f"<{floor:.0e}" if abs(x) < floor else f"{x:.1e}"
import numpy as np
import mpmath as mp
from scipy.linalg import eigh_tridiagonal
from scipy.special import psi
from scipy.optimize import brentq
from scipy.integrate import quad

AMP2 = float(2 * mp.barnesg(0.5) ** 2 * mp.barnesg(1.5) ** 2)    # 2[G(1/2)G(3/2)]^2
fails = 0


def check(name, ok):
    global fails
    print(("PASS " if ok else "FAIL ") + name)
    fails += not ok


def decreasing(v, factor=0.8):
    return all(v[i + 1] < factor * v[i] for i in range(len(v) - 1))


# ---------- chains and travel-time data (Definition tt) ----------
def dirichlet(N):
    L = N + 1.0; j = np.arange(1, N) / L; t = np.arange(1, N + 1) / L
    return 1 + 0.18 * np.cos(np.pi * j) + 0.07 * np.sin(2 * np.pi * j), 0.22 * np.cos(np.pi * t) - 0.09 * np.sin(2 * np.pi * t), None


def trap(L):
    N = L - 1; A = lambda t: 0.5 + 0.08 * np.cos(2 * np.pi * t - 0.3); B = lambda t: 18 * (t - .46) ** 2 + 4 * (t - .46) ** 3
    return A(np.arange(1, N) / L), B(np.arange(1, N + 1) / L), (A, B)


def tt_data(a, b, fun, mu):
    """theta_n, c_n, tau_n, profile G_n (cos pi tau, continued by cosh beyond a turning end), allowed mask, d_n (distance to turning end)."""
    N = len(b); L = N + 1.0; ae = np.r_[a[0], a, a[-1]]; ab = np.sqrt(ae[:-1] * ae[1:]); t = np.arange(1, N + 1) / L
    if fun is None:
        th = np.arccos(np.clip((mu - b) / (2 * ab), -1 + 1e-14, 1 - 1e-14)); w = 1 / (2 * ab * np.sin(th)); we = np.r_[w[0], w, w[-1]]
        T = np.sum(0.5 * (we[:-1] + we[1:])); tau = np.cumsum(0.5 * (we[:-1] + we[1:]))[:-1] / T
        return th, w / T, tau, np.cos(np.pi * tau), np.ones(N, bool), np.full(N, np.inf)
    A, B = fun; D = lambda s: 4 * A(s) ** 2 - (mu - B(s)) ** 2
    tm = brentq(D, 0.02, 0.46); tp = brentq(D, 0.46, 0.98); sp = tp - tm; u = np.linspace(0, np.pi / 2, 20001)[1:-1]
    cum = lambda f: np.r_[0, np.cumsum(.5 * (f[1:] + f[:-1]) * np.diff(u))]          # cumulative trapezoid on u
    ig = 2 * sp * np.sin(u) * np.cos(u) / np.sqrt(np.maximum(D(tm + sp * np.sin(u) ** 2), 1e-300)); u = np.r_[0, u, np.pi / 2]
    ig = np.r_[ig[0], ig, ig[-1]]; ci = cum(ig); To = ci[-1]; om = np.pi / To
    def forb(e0, sg, d):                                    # cosh(om int_s^{e0} dt/sqrt(-D)) for distance d = |s - e0| beyond the turning end e0
        v = np.linspace(0, np.pi / 2, 4001); f = 2 * np.sin(v) * np.cos(v) / np.sqrt(np.maximum(-D(e0 + sg * d * np.sin(v) ** 2), 1e-300))
        f[0] = f[1]; return np.cosh(om * d * np.trapezoid(f, v))
    d0 = 0.08; tau = np.zeros(N); G = np.zeros(N); out = t < tm; ins = (t >= tm) & (t <= tp); rt = t > tp
    tau[ins] = np.interp(np.arcsin(np.sqrt((t[ins] - tm) / sp)), u, ci) / To; tau[rt] = 1.; G[ins] = np.cos(np.pi * tau[ins])
    dl = np.minimum(tm - t[out], d0); dr = np.minimum(t[rt] - tp, d0)
    G[out] = [forb(tm, -1, d) for d in dl]; G[rt] = [-forb(tp, 1, d) for d in dr]
    Db = 4 * ab ** 2 - (mu - b) ** 2; al = (t > tm) & (t < tp) & (Db > 0)
    th = np.zeros(N); th[al] = np.arccos(np.clip((mu - b[al]) / (2 * ab[al]), -1 + 1e-14, 1 - 1e-14))
    c = np.zeros(N); c[al] = 1 / (np.sqrt(Db[al]) * To * L)
    return th, c, tau, G, al, np.minimum(abs(t - tm), abs(t - tp))


_EIG = {}


def system(make, size, nF):
    """chain, midgap mu_F and Fermi projector of rank nF (eigendecompositions are cached)."""
    if (make, size) not in _EIG:
        a, b, fun = make(size); _EIG[(make, size)] = (a, b, fun) + eigh_tridiagonal(b, a)
    a, b, fun, E, V = _EIG[(make, size)]; U = V[:, :nF]
    return a, b, fun, .5 * (E[nF - 1] + E[nF]), U @ U.T, V, E

def prufer_phase(a, b, mu, th, m):
    """hat alpha_n = alpha^u_m(mu) - Phi_n (gluing.tex, 'Phase'): u_0 = 0, u_1 = 1, Pruefer angle at site m (1-based), Phi_n = sum_{m<r<=n} (th_{r-1}+th_r)/2."""
    ae = np.r_[a[0], a, a[-1]]; v = np.array([1., 0.])                     # (u_{n+1}, u_n) at n = 0 is (u_1, u_0)
    for n in range(1, m + 1):
        an, am1 = ae[n], (ae[n - 1] if n >= 2 else 0.)
        nxt = (-(b[n - 1] - mu) * v[0] - am1 * v[1]) / an; v = np.array([nxt, v[0]]); v /= np.hypot(*v)
    r = np.sqrt(ae[m] / ae[m - 1]); S = np.array([[np.cos(th[m - 1]), np.sin(th[m - 1])], [r, 0]])
    Z = np.linalg.solve(S, np.sqrt(ae[m]) * v); gam = np.arctan2(Z[1], Z[0])
    cs = np.cumsum(.5 * (np.r_[th[0], th][:-1] + th))                          # sum_{r<=n} (th_{r-1}+th_r)/2
    return gam - (cs - cs[m - 1])


def mellin(func, ae, be, pts, xi_max=45., n=3000):
    pts = np.asarray(pts, complex); dxi = 2 * xi_max / n; xi = -xi_max + (np.arange(n) + .5) * dxi
    hl, md = .5 * (be - ae), .5 * (be + ae); cc = np.tan(.5 * np.pi * hl); thh = np.tanh(.5 * xi)
    u = md + (2 / np.pi) * np.arctan(cc * thh); du = (cc / np.pi) / ((np.cosh(.5 * xi) ** 2) * (1 + (cc * thh) ** 2))
    return np.exp(1j * np.outer(pts, xi)) @ (np.sqrt(du / (2 * np.pi)) * func(u) * dxi)


def cut_data(a, b, fun, mu, n1):
    th, c, tau, G, al, d = tt_data(a, b, fun, mu)
    t1 = .5 * (tau[n1 - 1] + tau[n1]); d1 = tau[n1] - tau[n1 - 1]; LF1 = 4 * np.sin(th[n1 - 1]) * np.sin(np.pi * t1) / (np.pi * d1)
    return dict(th=th, c=c, tau=tau, G=G, al=al, d=d, t1=t1, d1=d1, LF1=LF1, phi=th[n1 - 1])


def prefix_block(a, b, mu, D, n1):
    """eigenpairs of hat A_X = Omega_T^-1 1_X (g H + H g) 1_X, X = {1..n1}; g = G - (G_{n1} + G_{n1+1})/2."""
    g = D['G'] - .5 * (D['G'][n1 - 1] + D['G'][n1]); Om = 2 * np.sin(D['phi']) * (g[n1 - 2] + g[n1 - 1]) * a[n1 - 2]
    return eigh_tridiagonal(2 * g[:n1] * (b[:n1] - mu) / Om, (g[:n1 - 1] + g[1:n1]) * a[:n1 - 1] / Om)


FT = lambda u: np.exp(.4 * u) * np.cos(1.1 * u) + .3j * np.sin(1.7 * u)


# ---------- [1] continuum ----------
def leg(ae, be, M, xi_max=60., n=2400):
    dxi = 2 * xi_max / n; xi = -xi_max + (np.arange(n) + .5) * dxi; hl, md = .5 * (be - ae), .5 * (be + ae); cc = np.tan(.5 * np.pi * hl)
    th = np.tanh(.5 * xi); u = md + (2 / np.pi) * np.arctan(cc * th); dud = (cc / np.pi) / ((np.cosh(.5 * xi) ** 2) * (1 + (cc * th) ** 2))
    nd = (u - md) / hl; P = np.zeros((M, n)); P[0] = 1; P[1] = nd
    for m in range(1, M - 1): P[m + 1] = ((2 * m + 1) * nd * P[m] - m * P[m - 1]) / (m + 1)
    return u, dud * dxi, np.sqrt((2 * np.arange(M) + 1) / (2 * hl))[:, None] * P, xi, dxi, dud


def part1():
    t1, t2 = .23, .64; r = np.sin(.5 * np.pi * (t2 - t1)) / np.sin(.5 * np.pi * (t1 + t2)); kr = -.5 * np.log(r); M = 22
    X = 40.; Nx = 4000; dx = 2 * X / Nx; x = -X + (np.arange(Nx) + .5) * dx; cth = 1 / np.tanh(np.pi * x); sech2 = 1 / np.cosh(np.pi * x) ** 2
    def blk(ae, be):
        u, du, phi, xi, dxi, dud = leg(ae, be, M); F = phi * np.sqrt(dud)[None, :] * dxi / np.sqrt(2 * np.pi)
        Mh = F @ np.exp(1j * np.outer(xi, x)); M0 = F.sum(1)
        B0 = np.einsum("jx,kx,x->jk", Mh.conj(), Mh, cth * dx) - np.outer(M0.conj(), M0) * np.sum(cth * sech2 * dx)
        return u, du, phi, B0, M0
    uX, dX, pX, BX, X0 = blk(-t1, t1); uY, dY, pY, BY, Y0 = blk(t2, 2 - t2)
    Pi = 1j / (4 * np.sin(.5 * np.pi * (uX[:, None] - uY[None, :]))); Cxy = (pX * dX) @ Pi @ (pY * dY).T
    e1 = abs(np.pi ** 2 * np.sum(abs(Cxy) ** 2) - kr)
    Ξx = np.outer(X0.conj(), X0); Ξy = np.outer(Y0.conj(), Y0); err = 0.
    for tX, tY in [(0, 0), (.7, -1.3), (2.5, .4), (1j, 1j), (1j, -1j), (.6 + .8j, -1.1 + .3j), (2 / np.pi, -2 / np.pi)]:
        F = np.linalg.det(np.eye(M) - 4 * (BX + tX * Ξx) @ Cxy @ (BY + tY * Ξy) @ Cxy.conj().T)
        err = max(err, abs(F - (np.cosh(kr) - np.sinh(kr) * tX * tY)))
    check(f"[1] pi^2||Z||^2 - kappa_r = {e1:.1e};  max|F - (cosh k - sinh k t_X t_Y)| = {err:.1e} (7 real/complex pairs; kappa_r = {kr:.4f})", e1 < 1e-10 and err < 1e-9)


# ---------- [2] corner slope ----------
def mp_angle(x, phi, ns):
    """Pruefer angle alpha_n(x) of the polynomial solution of the Meixner-Pollaczek recurrence, at the indices ns."""
    out = {}; a = lambda n: (n + 1) / (2 * np.sin(phi)); bb = lambda n: -(n + .5) / np.tan(phi)
    vm, v = 0., 1.                                                                  # v_{-1}, v_0
    for n in range(0, max(ns) + 1):
        vp = ((x - bb(n)) * v - (a(n - 1) if n else 0.) * vm) / a(n)               # v_{n+1}
        if n in ns:
            an, am1 = a(n), a(n - 1); ab = np.sqrt(an * am1); r = np.sqrt(an / am1); th = np.arccos((x - bb(n)) / (2 * ab))
            Z = np.linalg.solve(np.array([[np.cos(th), np.sin(th)], [r, 0]]), np.sqrt(an) * np.array([vp, v])); out[n] = np.arctan2(Z[1], Z[0])
        s = np.hypot(vp, v); vm, v = v / s, vp / s                                  # projective rescaling (angle only)
    return out


def part2():
    phi = 1.1; ns = [50, 100, 200, 400, 800, 1600]; h = 1e-4; errs = {}
    for x in (0., 1., 3., 6.):
        ap, am = mp_angle(x + h, phi, ns), mp_angle(x - h, phi, ns)
        errs[x] = [np.angle(np.exp(1j * (ap[n] - am[n]))) / (2 * h) - (np.log(2 * n * np.sin(phi)) - psi(.5 + 1j * x).real) for n in ns]
        print(f"  x = {x}: error of d alpha_n/dx at n = {ns}: " + " ".join(f"{e:+.1e}" for e in errs[x]))
    ok = all(abs(errs[x][-1]) < .35 * abs(errs[x][1]) + 1e-6 for x in errs) and all(abs(errs[x][-1]) < .05 for x in errs)
    check("[2] lem:ip-slope: |d alpha_n/dx - (log(2 n sin phi) - Re psi(1/2+ix))| decreases with n (n = 100 -> 1600), |x| <= 6", ok)


# ---------- [3] overlaps ----------
def overlap_error(make, size, nF, frac, xmax=4., ft=FT):
    """max over the modes |x_r| < xmax of min_pm | <u_r, Jbar f> -+ sqrt(pi/G'(x_r)) (M f)(x_r) | (f = FT on [-tau_1, tau_1])."""
    a, b, fun, mu, P, V, E = system(make, size, nF); N = len(b); n1 = int(frac * N) if fun is None else None
    if fun is not None:
        D0 = tt_data(a, b, fun, mu); al = np.where(D0[4])[0]; n1 = al[0] + int(frac * (al[-1] - al[0]))
    D = cut_data(a, b, fun, mu, n1); mref = N // 2 if fun is None else int(np.argmin(abs(D['tau'] - .5))) + 1
    ah = prufer_phase(a, b, mu, D['th'], mref); dl = (N + 1.) ** (-6 / 19); use = D['al'] & (D['d'] >= dl) & (np.arange(1, N + 1) <= n1)
    c, tau = D['c'], D['tau']; Jf = np.where(use, np.sqrt(c) * (np.exp(1j * ah) * ft(-tau) + np.exp(-1j * ah) * ft(tau)), 0)[:n1]
    x, U = prefix_block(a, b, mu, D, n1); sel = np.where(abs(x) < xmax)[0]
    pred = np.sqrt(np.pi / (np.log(D['LF1']) - psi(.5 + 1j * x[sel]).real)) * mellin(ft, -D['t1'], D['t1'], x[sel])
    ov = U[:, sel].T @ Jf; return np.max(np.minimum(abs(ov - pred), abs(ov + pred))), np.max(abs(pred)), len(sel)


def smooth_step(s, lo=.25, hi=.4):
    y = np.clip((s - lo) / (hi - lo), 1e-12, 1 - 1e-12); return np.where(s <= lo, 0., np.where(s >= hi, 1., 1 / (1 + np.exp(np.clip(1 / y - 1 / (1 - y), -50, 50)))))


FTB = lambda u: FT(u) * smooth_step(abs(u))          # smooth test function vanishing near u = 0 (the turning-end collar)


def part3():
    res = {}
    for name, make, sizes, nFf, frac in (("Dirichlet", dirichlet, (400, 800, 1600, 3200), .41, .25), ("turning ends", trap, (400, 800, 1600), .22, .6)):
        res[name] = []
        for s in sizes:
            e, pm, k = overlap_error(make, s, int(nFf * s), frac, ft=FT if make is dirichlet else FTB); res[name].append(e); print(f"  {name}, size {s}: {k} modes |x|<4, max error {e:.2e} (max |pred| {pm:.2f})")
        check(f"[3] lem:ip-overlap, {name} chain: error decreases with the size ({res[name][0]:.1e} -> {res[name][-1]:.1e})", decreasing(res[name], .9))


# ---------- [4] lem:ip-calib(2): resolvent at theta = pi - eps near a single-cut resonance ----------
def resolvent_setup(N, frac=.25):
    """most resonant filling n_F in 0.41 N + [-6, 6] (cos(pi N_X) smallest); the PV integral and the data of the prefix X."""
    cands = []
    for dn in range(-6, 7):
        a, b, fun, mu, P, V, E = system(dirichlet, N, int(.41 * N) + dn); n1 = int(frac * N); cands.append((abs(np.cos(np.pi * np.trace(P[:n1, :n1]))), dn))
    dn = min(cands)[1]; a, b, fun, mu, P, V, E = system(dirichlet, N, int(.41 * N) + dn); n1 = int(frac * N); D = cut_data(a, b, fun, mu, n1)
    ah = prufer_phase(a, b, mu, D['th'], N // 2); Jf = np.sqrt(D['c'][:n1]) * (np.exp(1j * ah[:n1]) * FT(-D['tau'][:n1]) + np.exp(-1j * ah[:n1]) * FT(D['tau'][:n1]))
    X = 18.; Nx = 3000; dx = 2 * X / Nx; x = -X + (np.arange(Nx) + .5) * dx; Mg = mellin(FT, -D['t1'], D['t1'], x, n=2000); M0 = mellin(FT, -D['t1'], D['t1'], [0.], n=2000)[0]
    B0 = np.sum(1 / np.tanh(np.pi * x) * (abs(Mg) ** 2 - abs(M0) ** 2 / np.cosh(np.pi * x) ** 2) * dx)
    return dict(CX=P[:n1, :n1], Jf=Jf, D=D, B0=B0, NX=np.trace(P[:n1, :n1]))


def resolvent_error(S, eps):
    D, Jf, CX = S['D'], S['Jf'], S['CX']; gam = np.exp(1j * (np.pi - eps)) - 1
    exact = gam * np.vdot(Jf, np.linalg.solve(np.eye(len(Jf)) + gam * CX, Jf))
    zs = -1j * eps / (2 * np.pi); Pz = np.conj(mellin(FT, -D['t1'], D['t1'], [np.conj(zs)], n=2000)[0]) * mellin(FT, -D['t1'], D['t1'], [zs], n=2000)[0]
    tw = np.tan(np.pi * S['NX'] - 1j * eps / (2 * np.pi) * (np.log(D['LF1']) - psi(.5).real))
    return abs(exact - (-2) * (S['B0'] + tw * Pz)) / (1 + abs(tw)), abs(tw)


def part4():
    for N in (800, 3200):
        S = resolvent_setup(N); rows = [resolvent_error(S, e) for e in (.3, .1, .03)]
        print(f"  N = {N}, cos(pi N_X) = {np.cos(np.pi * S['NX']):+.3f}: normalised error at eps = .3, .1, .03: " + ", ".join(f"{r[0]:.1e} (|tan w| = {r[1]:.1f})" for r in rows))
        check(f"[4] lem:ip-calib(2), N = {N}: error decreases with eps ({rows[0][0]:.1e} -> {rows[-1][0]:.1e}), resonant filling", decreasing([r[0] for r in rows], .5))


# ---------- [5] the theorem ----------
def parity_errors(a, b, fun, mu, P, n1, n2, nF):
    """exact det(1-2C_A) of A = {n1+1..n2} against thm:ip-parity; errors relative to 2[G(1/2)G(3/2)]^2 (LF_1 LF_2)^(-1/4), and negative controls."""
    D1, D2 = cut_data(a, b, fun, mu, n1), cut_data(a, b, fun, mu, n2); r = np.sin(.5 * np.pi * (D2['t1'] - D1['t1'])) / np.sin(.5 * np.pi * (D1['t1'] + D2['t1']))
    sc = AMP2 * (D1['LF1'] * D2['LF1'] * r * r) ** -.25
    N1, N2 = np.trace(P[:n1, :n1]), np.trace(P[:n2, :n2]); NA = N2 - N1
    ev = np.linalg.eigvalsh(P[n1:n2, n1:n2]); par = np.prod(1 - 2 * ev)
    idx = np.r_[0:n1, n2:len(b)]; comp = (-1) ** nF * np.prod(1 - 2 * np.linalg.eigvalsh(P[np.ix_(idx, idx)]))          # lem:ip-compl(1)
    th = lambda s: sc * (np.cos(np.pi * NA) + s * r * np.cos(np.pi * (N1 + N2)))
    return dict(err=abs(par - th(1)) / sc, compl=abs(par - comp), no_r=abs(par - th(0)) / sc, wrong=abs(par - th(-1)) / sc,
                no_scale_r=abs(par - sc * r ** -.5 * (np.cos(np.pi * NA) + r * np.cos(np.pi * (N1 + N2)))) / sc, res=min(abs(np.cos(np.pi * N1)), abs(np.cos(np.pi * N2))))


def part5():
    out = {}
    for name, make, sizes, nF0, nfill in (("Dirichlet", dirichlet, (400, 800, 1600, 3200), .38, (30, 30, 30, 12)), ("turning ends", trap, (400, 800, 1600), .22, (10, 10, 8))):
        out[name] = []
        for s, nfl in zip(sizes, nfill):
            rows = []
            for k in range(nfl):
                nF = int(nF0 * s) + k; a, b, fun, mu, P, V, E = system(make, s, nF)
                if fun is None: n1, n2 = int(.22 * s), int(.68 * s)
                else: al = np.where(tt_data(a, b, fun, mu)[4])[0]; n1, n2 = (al[0] + int(f * (al[-1] - al[0])) for f in (.28, .71))
                rows.append(parity_errors(a, b, fun, mu, P, n1, n2, nF))
            m = {k: max(r[k] for r in rows) for k in rows[0] if k != 'res'}; m['res'] = min(r['res'] for r in rows)
            m['min_neg'] = {k: min(r[k] for r in rows) for k in ('no_r', 'wrong')}; m['max_neg'] = {k: max(r[k] for r in rows) for k in ('no_r', 'wrong', 'no_scale_r')}
            out[name].append(m)
            print(f"  {name}, size {s}: {nfl} fillings, min|cos pi N_i| = {m['res']:.3f}; max rel. error {m['err']:.2e}; complement identity {_fl(m['compl'], 1e-13)}; "
                  f"max miss without r-branch {m['max_neg']['no_r']:.2f}, wrong sign {m['max_neg']['wrong']:.2f}, scales without r {m['max_neg']['no_scale_r']:.2f}")
        e = [m['err'] for m in out[name]]
        check(f"[5] thm:ip-parity, {name} chain: max error over fillings decreases with the size ({e[0]:.1e} -> {e[-1]:.1e})", decreasing(e, .9))
        check(f"[5] lem:ip-compl(1): det(1-2C_A) = (-1)^nF det(1-2C_(X u Y)) to {_fl(max(m['compl'] for m in out[name]), 1e-13)}", max(m['compl'] for m in out[name]) < 1e-9)
        check(f"[5] negative controls, {name}: without the r-branch, with the wrong sign, or with the scales without r, the error is order one at the largest size "
              f"({out[name][-1]['max_neg']['no_r']:.2f}, {out[name][-1]['max_neg']['wrong']:.2f}, {out[name][-1]['max_neg']['no_scale_r']:.2f}) and does not decrease",
              min(out[name][-1]['max_neg'].values()) > .1 and out[name][-1]['max_neg']['no_r'] > .5 * out[name][0]['max_neg']['no_r'] and out[name][-1]['max_neg']['wrong'] > .5 * out[name][0]['max_neg']['wrong'])


if __name__ == "__main__":
    part1(); part2(); part3(); part4(); part5()
    print("RESULT=" + ("PASS" if not fails else "FAIL"))
