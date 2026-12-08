#!/usr/bin/env python3
"""Public Figure 2 (fig:locality): the leading logarithm is local; individual levels are not.

(a) variance against log N for a smooth open chain and the harmonic trap (res:local, cor:ttvar).
(b), (c) a smooth mirror-symmetric chain with two narrow wells and a wide central orbit carrying the cut (Part C): the tunnelling
doublet of the two wells, swept through resonance by a bump on the right well, adds one entanglement level lambda_* that follows the
two-level law of prop:res-twolevel, while the levels of the central orbit stay put (thm:res-doublet(v)).
The satellite construction of prop:cbtrap (Part A) and a barrier-well check (Part B) are retained in the log, unplotted.
Finite-chain plots illustrate statements and do not prove asymptotic laws.
"""
# log: verify_w1_physics_fig1_locality.txt
import os as _os_pin
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    _os_pin.environ[_v] = "1"  # BLAS thread count changes rounding-level output
def _fl(x, floor=1e-12):
    """Rounding-level residuals print as a bound, not as noise."""
    return f"<{floor:.0e}" if abs(x) < floor else f"{x:.1e}"
import math
import time

import numpy as np
import scipy.linalg as sl

import w1_figcommon as C
from w1_figcommon import BLACK, BLUE, GAMMA, GREY, ORANGE, RED, SKY, SLOPE, plt

t_run = time.time()
ck = C.Checker()
TWO_PI2 = 2 * math.pi ** 2

# ------------------------------------------------------------------------------------------------- (a)
def smooth_chain(L):
    """chain 'bulk' of verify_w1_smooth_critical.py: no turning point at the Fermi level."""
    N = 2 * L
    s = np.arange(1, N + 1) / L
    return 1 + 0.3 * np.sin(1.3 * s[:-1]), 0.4 * np.cos(2.1 * s), 0.1, N


def occupied(a, b, mu):
    E, U = sl.eigh_tridiagonal(b, a, select='v', select_range=(-np.inf, mu))
    return E, U


print('== (a) number variance vs log L')
Ls_s = [100, 141, 200, 283, 400, 566, 800, 1131]
Vs, Ps, Fs = [], [], []
for L in Ls_s:
    a, b, mu, N = smooth_chain(L)
    _, U = occupied(a, b, mu)
    lam = np.linalg.eigvalsh(U[:L].T @ U[:L])
    Vs.append(C.variance(lam))
    d = C.tt_setup(a, b, mu, L, vectors=False)
    Ps.append((math.log(N * d['F']) + 1 + GAMMA) / TWO_PI2)       # cor:ttvar with L F = N F
Vs, Ps = np.array(Vs), np.array(Ps)
print('  no turning point: L =', Ls_s)
print('     V_L        =', np.round(Vs, 5))
print('     prediction =', np.round(Ps, 5))

V0, X0 = 4.0, 0.4
Ns_t = [500, 707, 1000, 1414, 2000, 2828]
Vt, Pt = [], []
for N in Ns_t:
    U, k, muF = C.trap_data(N, V0, 0.0)
    n0 = int(round(X0 * N))
    var = C.prefix_variance(U, [n0])
    Vt.append(var[n0])
    orb = C.trap_orbit(muF, V0)
    Pt.append((orb.Lambda((n0 + 0.5) / N, N) + 1 + GAMMA) / TWO_PI2)
Vt, Pt = np.array(Vt), np.array(Pt)
print('  harmonic trap: N =', Ns_t)
print('     V_L        =', np.round(Vt, 5))
print('     prediction =', np.round(Pt, 5))

for name, Ls, V in (('no turning point', Ls_s, Vs), ('harmonic trap', Ns_t, Vt)):
    sel = np.array(Ls) >= 200 if name == 'no turning point' else np.array(Ls) >= 700
    sl_fit = np.polyfit(np.log(np.array(Ls)[sel]), V[sel], 1)[0]
    print(f'  {name}: least-squares slope of V_L in log L = {sl_fit:.4f} (1/(2 pi^2) = {SLOPE:.4f})')
    ck(f'{name}: slope of V_L against log L within 8% of 1/(2 pi^2)', abs(sl_fit / SLOPE - 1) < 0.08, f'{sl_fit:.4f}')
ck('caption: smooth-chain variance residual < 2.6e-3 for L >= 200 (cor:ttvar)',
   np.max(np.abs((Vs - Ps)[np.array(Ls_s) >= 200])) < 2.6e-3, f'max {np.max(np.abs((Vs - Ps)[np.array(Ls_s) >= 200])):.1e}')
ck('caption: harmonic-trap variance residual < 1.8e-3 at x0 = 0.4, N >= 500 (cor:ttvar)',
   np.max(np.abs(Vt - Pt)) < 1.8e-3, f'max {np.max(np.abs(Vt - Pt)):.1e}')
ck('negative control (effective length halved, F -> F/2: prediction lowered by log(2)/(2 pi^2) = 0.035) is rejected for both chains: residual >= 0.025 for L >= 200',
   np.min((Vs - (Ps - math.log(2) / TWO_PI2))[np.array(Ls_s) >= 200]) > 0.025 and np.min(Vt - (Pt - math.log(2) / TWO_PI2)) > 0.025)

# ------------------------------------------------------------------------------------------------- (b)
print('== (b) satellite doublet (prop:cbtrap)')


def corr_spectrum(a, b, mu, n_left):
    E, U = sl.eigh_tridiagonal(b, a)
    Uo = U[:n_left, E <= mu]
    return E, np.linalg.eigvalsh(Uo @ Uo.T)


N = 400
E0, lam0 = corr_spectrum(np.ones(N - 1), np.zeros(N), 0.0, N // 2)
g = np.min(np.abs(E0))
eps = 1e-3
aS = np.concatenate([[eps], np.ones(N - 1), [eps]])
_, lamS = corr_spectrum(aS, np.zeros(N + 2), 0.0, N // 2 + 1)
ref = np.sort(np.concatenate([lam0, [0.5]]))
dev = np.max(np.abs(np.sort(lamS) - ref))
near = np.min(np.abs(lamS - 0.5))
ck('Part A (eps = 1e-3, N = 400): spec C = spec C0 + {1/2} within eps/g (g = dist(mu, spec Y0))', dev <= eps / g and near < 1e-12,
   f'deviation {dev:.1e} <= {eps / g:.1e}; |lambda - 1/2|_min = {_fl(near)}')
eA0, eA1 = C.logits(lam0), C.logits(lamS)
ck('Part A: the satellite chain has the logit e = 0 (to 1e-12), the free chain has none', np.min(np.abs(eA1)) < 1e-12 and np.min(np.abs(eA0)) > 0.1,
   f'min |e|: {_fl(np.min(np.abs(eA1)))} vs {np.min(np.abs(eA0)):.3f}')
EE = sl.eigh_tridiagonal(np.zeros(N + 2), aS, eigvals_only=True)
i2 = np.argsort(np.abs(EE))[:2]
ck('Part A: tunnelling doublet of the satellites with splitting 2 eps^2 straddles mu = 0', abs(abs(EE[i2[0]] - EE[i2[1]]) - 2 * eps ** 2) < 0.2 * 2 * eps ** 2 and EE[i2[0]] * EE[i2[1]] < 0)


def build(Nn, dw, hw=14, th=5, Bh=3.0, amp=0.3, xw=0.15):
    n = np.arange(1, Nn + 1)
    x = (n - 0.5) / Nn
    b = amp * np.cos(2 * np.pi * x)
    for c in (xw, 1 - xw):
        d = np.abs(n - 0.5 - c * Nn)
        b = b + np.where(d < hw, dw, 0.0) + np.where((d >= hw) & (d < hw + th), Bh, 0.0)
    return np.ones(Nn - 1), b


NB = 1200
best = None
for dw in np.linspace(-1.9, 0.9, 281):
    a, b = build(NB, dw)
    E = sl.eigvalsh_tridiagonal(b, a)
    for i in np.where(np.diff(E) < 1e-5)[0]:
        Ed = 0.5 * (E[i] + E[i + 1])
        if not (-1.4 < Ed < 0.9):
            continue
        dd = min(E[i] - E[i - 1], E[i + 2] - E[i + 1])
        if best is None or dd > best[0]:
            best = (dd, dw, i, E[i + 1] - E[i])
dd, dw, i, split = best
a, b = build(NB, dw)
E = sl.eigvalsh_tridiagonal(b, a)
mu, mu_c = 0.5 * (E[i] + E[i + 1]), 0.5 * (E[i - 1] + E[i])
_, lamB = corr_spectrum(a, b, mu, NB // 2)
_, lamBc = corr_spectrum(a, b, mu_c, NB // 2)
eB, eBc = C.logits(lamB), C.logits(lamBc)
win, winc = eB[np.abs(eB) < 3.5], eBc[np.abs(eBc) < 3.5]
gain = C.variance(lamB[(lamB > 1e-12) & (lamB < 1 - 1e-12)]) - C.variance(lamBc[(lamBc > 1e-12) & (lamBc < 1 - 1e-12)])
print(f'  Part B: well depth dw = {dw:.2f} (chosen on the grid -1.9:0.01:0.9 to maximise the distance of the doublet from the other levels), '
      f'doublet at E = {0.5 * (E[i] + E[i + 1]):+.6f}, level below at {E[i - 1]:+.6f}, mu = {mu:+.6f}, control mu = {mu_c:+.6f}')
ck(f'Part B (N = {NB}): mirror-symmetric chain, doublet split {split:.1e} < 1e-5 with other levels >= {dd * NB:.1f}/N away',
   np.max(np.abs(b - b[::-1])) < 1e-12 and split < 1e-5 and dd * NB > 1.0)
ck('Part B: one more eigenvalue in |e| < 3.5 than the control, it sits at e = 0 to 1e-3 and gains variance 1/4 to 5e-3',
   len(win) == len(winc) + 1 and np.min(np.abs(win)) < 1e-3 and abs(gain - 0.25) < 5e-3, f'min|e| = {_fl(np.min(np.abs(win)))}, gain {gain:.4f}')

# ------------------------------------------------------------------------------------------------- (b), (c)
print('== Part C: resonant doublet of two remote wells, swept through resonance (thm:res-doublet, prop:res-twolevel)')
LC, VC, WN = 100, 2.5, 0.05
tC = (np.arange(1, LC + 1) - 0.5) / LC


def gauss(c, w):
    return np.exp(-((tC - c) / w) ** 2)


def wells(d):
    return np.ones(LC - 1), VC * (1 - gauss(0.1, WN) - gauss(0.9, WN) - gauss(0.5, 0.17)) + d * gauss(0.9, WN)


def hmat(a, b, m, E, Ec):
    """h(E) of prop:res-twolevel for the split link (m, m+1); levels of the two halves nearest Ec (as in verify_w1_resonant_doublet.py)."""
    EL, VL = sl.eigh_tridiagonal(b[:m], a[:m - 1])
    ER, VR = sl.eigh_tridiagonal(b[m:], a[m:])
    p, q = np.argmin(abs(EL - Ec)), np.argmin(abs(ER - Ec))
    u, v, am = VL[-1, p], VR[0, q], a[m - 1]
    rL = np.sum(np.delete(VL[-1] ** 2, p) / (np.delete(EL, p) - E))
    rR = np.sum(np.delete(VR[0] ** 2, q) / (np.delete(ER, q) - E))
    kap = 1.0 / (1.0 - am ** 2 * rL * rR)
    return np.array([[EL[p] - kap * am ** 2 * u ** 2 * rR, kap * am * u * v], [kap * am * u * v, ER[q] - kap * am ** 2 * v ** 2 * rL]])


a, b = wells(0.0)
assert np.max(np.abs(b - b[::-1])) < 1e-12
E, U = sl.eigh_tridiagonal(b, a)
wsum = np.sum(U[(tC < 0.2) | (tC > 0.8)] ** 2, axis=0)
cand = [k for k in range(LC - 1) if wsum[k] > .99 and wsum[k + 1] > .99 and E[k + 1] - E[k] < 1e-4]
kd = min(cand, key=lambda k: abs(E[k] - 0.04))
Ec = 0.5 * (E[kd] + E[kd + 1])
mC = int(np.argmax(np.where((tC > 0.12) & (tC < 0.35), b, -9))) + 1          # barrier link between the left well and the centre
n0C = int(0.42 * LC)                                                         # cut on the central orbit
D2 = 4 - (Ec - b) ** 2
edges = tC[np.where(np.diff((D2 > 0).astype(int)))[0]]
others = np.min(np.abs(np.delete(E, [kd, kd + 1]) - Ec))
print(f'  L={LC}: doublet at E={Ec:.5f}, splitting {E[kd + 1] - E[kd]:.2e}, other levels >= {others:.3f} away; split link m={mC}; '
      f'allowed intervals {np.round(edges, 3)}; cut n0={n0C}')
ck('Part C setting: three allowed regions (two narrow wells, a central orbit carrying the cut at distance >= 0.08 from its ends), '
   'doublet split < 1e-5 and other levels >= 0.02 away', len(edges) == 6 and edges[2] + .08 < n0C / LC < edges[3] - .08
   and E[kd + 1] - E[kd] < 1e-5 and others > 0.02)


def doublet_case(d):
    a, b = wells(d)
    E, U = sl.eigh_tridiagonal(b, a)
    k2 = np.sort(np.argsort(np.abs(E - Ec))[:2])
    mu = 0.5 * (E[k2[0]] + E[k2[1]])
    h = hmat(a, b, mC, E[k2[0]], Ec)
    Uo = U[:n0C, E <= mu]
    lam = np.linalg.eigvalsh(Uo @ Uo.T)
    Ue = U[:n0C, E < E[k2[0]] - 1e-9]                                   # control: both doublet members empty
    lam0 = np.linalg.eigvalsh(Ue @ Ue.T)
    return dict(lam=lam, lam0=lam0, Del=h[0, 0] - h[1, 1], tau=abs(h[0, 1]), psi=U[:, k2[0]], E=E, mu=mu, b=b,
                wA=float(np.sum(U[:n0C, k2[0]] ** 2)))


r0 = doublet_case(0.0)
print(f"  delta=0 (mirror symmetric): Delta/tau = {r0['Del'] / r0['tau']:+.2e} (split link off the midpoint), tau = {r0['tau']:.3e}")
dd = 1e-9
slope_d = (doublet_case(dd)['Del'] - doublet_case(-dd)['Del']) / (2 * dd)
sweep = []
for sv in np.linspace(-8, 8, 41):
    r = doublet_case(sv * r0['tau'] / abs(slope_d))
    pred = 0.5 * (1 - r['Del'] / np.hypot(r['Del'], 2 * r['tau']))
    extra = r['lam'][np.argmin(np.abs(r['lam'] - pred))]
    rest = np.delete(r['lam'], np.argmin(np.abs(r['lam'] - pred)))
    l1, l2 = np.sort(rest[(rest > 1e-10) & (rest < 1 - 1e-10)]), np.sort(r['lam0'][(r['lam0'] > 1e-10) & (r['lam0'] < 1 - 1e-10)])
    dev_rest = np.max(np.abs(l1 - l2)) if len(l1) == len(l2) else np.inf
    sweep.append((r['Del'] / r['tau'], extra, pred, dev_rest, r['wA']))
sweep = np.array(sweep)
err = np.max(np.abs(sweep[:, 1] - sweep[:, 2]))
print(f'  sweep Delta/tau in [{sweep[0, 0]:.1f}, {sweep[-1, 0]:.1f}]: lambda_* from {sweep[:, 1].min():.4f} to {sweep[:, 1].max():.4f}; '
      f'max |lambda_* - two-level law| = {err:.1e}; max deviation of the remaining spectrum from the doublet-empty control = {np.max(sweep[:, 3]):.1e}')
ck('Part C: the extra eigenvalue follows lambda_* = (1 - Delta/sqrt(Delta^2 + 4 tau^2))/2 to 2e-3 over the sweep (thm:res-doublet(v), prop:res-twolevel(c); errors O(e^-cL) at L = 100)',
   err < 2e-3)
ck('Part C: the remaining spectrum of C_A equals that with the doublet empty to 2e-3 (the levels of the central orbit do not move)',
   np.max(sweep[:, 3]) < 2e-3)
ck('Part C: lambda_* equals the weight ||1_A psi_-||^2 of the occupied doublet member on A to 2e-3', np.max(np.abs(sweep[:, 1] - sweep[:, 4])) < 2e-3,
   f'{np.max(np.abs(sweep[:, 1] - sweep[:, 4])):.1e}')
ck('Part C: in the mirror-symmetric chain lambda_* = 1/2 to 2e-3 (prop:res-twolevel(e)); the sweep takes it below 0.02 and above 0.98',
   abs(sweep[20, 1] - 0.5) < 2e-3 and sweep[:, 1].min() < 0.02 and sweep[:, 1].max() > 0.98, f'lambda_*(0) = {sweep[20, 1]:.5f}')
eC0 = C.logits(r0['lam0'])

# ------------------------------------------------------------------------------------------------- public figure
C.style()
plt.rcParams.update({'font.size': 9, 'axes.labelsize': 9, 'axes.titlesize': 9,
                     'legend.fontsize': 8, 'xtick.labelsize': 8, 'ytick.labelsize': 8})
fig = plt.figure(figsize=(C.W2, 3.25))
gs = fig.add_gridspec(1, 3, width_ratios=[1.05, 1, 1.05], wspace=0.43,
                      left=0.075, right=0.985, top=0.86, bottom=0.18)
ax, sketch, bx = [fig.add_subplot(gs[j]) for j in range(3)]
ax.plot(np.log(2*np.array(Ls_s)), Vs, 'o', color=BLUE, mfc='none', label='smooth chain')
ax.plot(np.log(2*np.array(Ls_s)), Ps, '-', color=BLUE)
ax.plot(np.log(Ns_t), Vt, 's', color=ORANGE, mfc='none', label='harmonic trap')
ax.plot(np.log(Ns_t), Pt, '-', color=ORANGE)
ax.text(.03, .97, 'common slope $1/(2\\pi^2)$: local\noffset: whole orbit', transform=ax.transAxes, fontsize=8, va='top')
ax.set(xlabel=r'$\log N$', ylabel=r'number variance $V$',
       xlim=(5,8.2), ylim=(.345,.51),title='Same leading logarithm')
ax.legend(loc='lower right', fontsize=8)
C.label(ax,'(a)',x=-.15)

# (b) geometry of the three-well chain and the shared doublet mode at resonance
xs_ = tC
xc = n0C / LC  # tC places site n at (n - 1/2)/LC, so the cut is at n0C/LC.
sketch.axvspan(0, xc, color=BLUE, alpha=.07, lw=0)
sketch.plot(xs_, r0['b'], color=BLACK, lw=.9, label=r'potential $b(x)$')
sketch.axhline(r0['mu'], color=RED, ls='--', lw=.9, label=r'Fermi energy $\mu$')
sketch.fill_between(xs_, r0['mu'], r0['mu'] + 14 * r0['psi'] ** 2, color=ORANGE, alpha=.8, lw=0,
                    label=r'$14|\psi_-|^2$ above $\mu$')
sketch.axvline(xc, color=GREY, ls=':', lw=.9)
sketch.text(xc / 2, 4.15, r'subsystem $A$', ha='center', color=BLUE, fontsize=8)
sketch.text(xc + .012, 2.0, 'cut', color=GREY, fontsize=8)
sketch.set(xlim=(0, 1), ylim=(-.7, 4.65), xlabel=r'position $x=(n-1/2)/N$', ylabel='energy',
           title='A shared remote fermion')
sketch.legend(loc='upper right', fontsize=8, bbox_to_anchor=(1.0, .9), framealpha=.9, frameon=True, edgecolor='none')
# Classically allowed sites satisfy |mu-b| < 2a (here a=1).
allowed = np.abs(r0['mu'] - r0['b']) < 2
sketch.plot(xs_, np.where(allowed, -.2, np.nan), color=BLUE, lw=3, solid_capstyle='butt')
sketch.text(.5, -.5, 'central orbit', ha='center', fontsize=8)
for xw_ in (.1, .9):
    sketch.text(xw_, -.5, 'well', ha='center', fontsize=8)
C.label(sketch, '(b)', x=-.15)

# (c) the entanglement levels as the right well is detuned
xx_ = sweep[:, 0]
for value in eC0[np.abs(eC0) <= 7]:
    bx.axhline(value, color=GREY, lw=.8)
xf = np.linspace(xx_.min(), xx_.max(), 400)
bx.plot(xf, 2 * np.arcsinh(xf / 2), color=ORANGE, lw=1.4, label='two-level law')
ee_x = np.log((1 - sweep[:, 1]) / sweep[:, 1])
bx.plot(xx_, ee_x, 'o', color=BLACK, mfc='none', ms=3.2, label='extra level (exact)')
bx.plot([], [], color=GREY, lw=.8, label='empty-doublet control')
bx.set(xlim=(xx_.min(), xx_.max()), ylim=(-7, 7), xlabel=r'well detuning $\Delta/|t|$', ylabel=r'entanglement energy $e$',
       title='One extra, tunable level')
bx.legend(loc='upper left', fontsize=8)
C.label(bx, '(c)', x=-.15)
C.save(fig,'w1_locality_hierarchy.pdf')
print(f'runtime {time.time()-t_run:.1f} s')
ck.finish('local logarithm and resonant-doublet extra level illustrated; satellite and barrier-well checks unplotted')
