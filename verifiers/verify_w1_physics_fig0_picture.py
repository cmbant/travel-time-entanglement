#!/usr/bin/env python3
"""Public Figure 1 (introduction): the physical picture on one lattice harmonic trap.

Chain: a_n = 1, b_n = 4(2n/N - 1)^2, Fermi level 0 (the trap of Fig. 4 and of verify_w1_traps.py 'harm'); cut X0 = 0.38.
  (a) local band, Fermi level, allowed orbit, cut and block A; ticks at equal steps of the orbit travel time tau.
  (b) the travel-time weight Omega_T^{-1} g of def:tt (cos(pi tau) on the orbit, cosh continuation beyond the turning
      point, lem:trapprofile) against the linear ramp with the same slope at the cut.
  (c) exact entanglement energies e_j against 2 pi x_r, x_r in spec A-hat (res:tt, thm:cbglobal); no fitted parameter.
  (d) number variance against cut position with the orbit prediction (cor:ttvar), two sizes.
Numerical illustration of proved statements; the checks below guard what the caption says. Exits nonzero on failure.
"""
# log: verify_w1_physics_fig0_picture.txt
import math
import time

import numpy as np
import scipy.linalg as sl

import w1_figcommon as C
from w1_figcommon import BLACK, BLUE, GAMMA, GREY, ORANGE, RED, SKY, plt
from verify_w1_traps import Profile, TRAPS

t0 = time.time()
ck = C.Checker()
V0, X0, NA = 4.0, 0.38, 1200
TWO_PI2 = 2 * math.pi ** 2


def trap_block(N, x0):
    A, dA, B, dB, mu0, _ = TRAPS['harm']
    n = np.arange(1, N + 1)
    a, b = np.ones(N - 1), B(n / N)
    E, V = sl.eigh_tridiagonal(b, a)
    k = int(np.searchsorted(E, mu0))
    muF = 0.5 * (E[k - 1] + E[k])
    pr = Profile(A, dA, B, dB, muF, ell=(N + 1) / N)
    c = np.array([pr.G(t) for t in n / N])
    n0 = int(x0 * N)
    g = c - 0.5 * (c[n0 - 1] + c[n0])
    H = np.diag(b - muF) + np.diag(a, 1) + np.diag(a, -1)
    T = g[:, None] * H + H * g[None, :]
    th = math.acos((muF - b[n0 - 1]) / 2)
    Om = 2 * math.sin(th) * (g[n0 - 2] + g[n0 - 1]) * a[n0 - 2]
    x = np.linalg.eigvalsh(T[:n0, :n0] / Om)
    Cm = V[:n0, :k] @ V[:n0, :k].T
    lam = np.linalg.eigvalsh(Cm)
    tau = np.array([pr.s(t) / pr.T for t in n / N])
    return dict(N=N, n0=n0, b=b, muF=muF, pr=pr, g=g, Om=Om, x=x, lam=lam, tau=tau, th=th)


# ------------------------------------------------------------------------------------------------- (b), (c)
R = trap_block(NA, X0)
n0, N = R['n0'], R['N']
print(f'== trap N={N}, cut n0={n0} (x0={(n0 + .5) / N:.4f}), turning points x-={R["pr"].tm:.4f}, x+={R["pr"].tp:.4f}, '
      f'Omega_T={R["Om"]:.3e}')
w = R['g'][:n0] / R['Om']                                     # weight on the block, zero at the cut link
slope = (w[n0 - 2] - w[n0 - 1])                               # per site at the cut
ramp = slope * (n0 + 0.5 - np.arange(1, n0 + 1))
ck('(b) the weight vanishes at the cut link: g_{n0} + g_{n0+1} = 0', abs(R['g'][n0 - 1] + R['g'][n0]) < 1e-12)
ck('(b) the weight is positive on the block and the ramp has its slope at the cut (to 2%)',
   np.all(w > 0) and abs((ramp[n0 - 2] - ramp[n0 - 1]) / slope - 1) < 0.02)
tcut = 0.5 * (R['tau'][n0 - 1] + R['tau'][n0])
hs = 0.5 * (tcut - R['tau'][n0 - 6]) * R['pr'].T * N
ck('(b) near the cut the weight is half the travel time to the cut: Omega^-1 g_{n0-5} = (S_cut - S_{n0-5})/2 to 2% (S in sites)',
   abs(w[n0 - 6] / hs - 1) < 0.02, f"{w[n0 - 6]:.4f} vs {hs:.4f}")
print(f'     weight at the left end of A {w[0]:.1f}, ramp there {ramp[0]:.1f}')

ex = C.logits(R['lam'])
pred = 2 * math.pi * R['x']
EW = 12.0
exw = ex[np.abs(ex) < EW]
prw = pred[np.abs(pred) < EW + 2]
err = np.array([np.min(np.abs(prw - e)) for e in exw])
paired = np.argmin(np.abs(prw[None, :] - exw[:, None]), axis=1)
ck('(c) each exact level is paired with a distinct, ordered prediction', np.all(np.diff(paired) > 0))
inner = EW - 1.0
cnt_ok = np.sum(np.abs(ex) < inner) == np.sum(np.abs(pred) < inner)
print(f'     {len(exw)} exact entanglement energies with |e| < {EW}; max |e - 2 pi x| = {err.max():.2e}; '
      f'central spacing {np.min(np.diff(exw)):.3f}')
ck(f'(c) every exact entanglement energy with |e| < {EW:.0f} is within 4e-2 of a level of 2 pi A-hat (spacing > 2), '
   f'and the counts agree on |e| < {inner:.0f}', err.max() < 4e-2 and cnt_ok,
   f'max error {err.max():.1e}, central error {err[np.abs(exw) < 5].max():.1e}')

# negative control: the ramp operator, normalised to the same slope, gets the levels wrong
gr = np.zeros(N)
gr[:n0] = (n0 + 0.5 - np.arange(1, n0 + 1)) * slope * R['Om']
Hb = np.diag(R['b'][:n0] - R['muF']) + np.diag(np.ones(n0 - 1), 1) + np.diag(np.ones(n0 - 1), -1)
Tr = gr[:n0, None] * Hb + Hb * gr[None, :n0]
xr = 2 * math.pi * np.linalg.eigvalsh(Tr / R['Om'])
err_r = np.array([np.min(np.abs(xr - e)) for e in exw])
ck('(c) negative control: the ramp with the same slope at the cut misses some level with |e| < 12 by more than 0.3',
   err_r.max() > 0.3, f'max ramp error {err_r.max():.2f}')

# ------------------------------------------------------------------------------------------------- (d)
var = {}
for Nv in (1000, 4000):
    U, k, muF = C.trap_data(Nv, V0, 0.0)
    orb = C.trap_orbit(muF, V0)
    cuts = sorted(set(int(round(f * Nv)) for f in np.linspace(0.04, 0.96, 47)))
    vv = C.prefix_variance(U, cuts)
    x0 = (np.array(cuts) + 0.5) / Nv
    V = np.array([vv[c] for c in cuts])
    xs = np.linspace(orb.xm + .004, orb.xp - .004, 240)
    curve = np.array([(orb.Lambda(x, Nv) + 1 + GAMMA) / TWO_PI2 for x in xs])
    bulk = (x0 > orb.xm + .08) & (x0 < orb.xp - .08)
    res = np.max(np.abs(V[bulk] - np.array([(orb.Lambda(x, Nv) + 1 + GAMMA) / TWO_PI2 for x in x0[bulk]])))
    var[Nv] = dict(x0=x0, V=V, xs=xs, curve=curve, res=res, orb=orb)
    print(f'     N={Nv}: max |V - orbit prediction| on cuts >= 0.08 inside the orbit = {res:.2e}')
ck('(d) orbit prediction within 6e-3 (N=1000) and 3e-3 (N=4000) for cuts at least 0.08 inside the orbit',
   var[1000]['res'] < 6e-3 and var[4000]['res'] < 3e-3)
far = var[4000]['x0'] < var[4000]['orb'].xm - 0.03
ck('(d) cuts in the forbidden region: variance below 1e-3 (N=4000)', np.max(var[4000]['V'][far]) < 1e-3)

# ------------------------------------------------------------------------------------------------- figure
C.style()
plt.rcParams.update({'font.size': 9, 'axes.labelsize': 9, 'axes.titlesize': 9,
                     'legend.fontsize': 8, 'xtick.labelsize': 8, 'ytick.labelsize': 8})
fig = plt.figure(figsize=(C.W2, 5.0))
gs = fig.add_gridspec(2, 2, wspace=.27, hspace=.52, left=.075, right=.985, top=.94, bottom=.09)
aS, aW, aL, aV = [fig.add_subplot(gs[i, j]) for i in (0, 1) for j in (0, 1)]
xc = (n0 + .5) / N
pr = R['pr']

# (a)
xx = np.linspace(0, 1, 400)
bb = V0 * (2 * xx - 1) ** 2
aS.axvspan(0, xc, color=BLUE, alpha=.07, lw=0)
aS.fill_between(xx, bb - 2, bb + 2, color=SKY, alpha=.35, lw=0, label='local energy band')
aS.plot(xx, bb, color=BLACK, lw=1, label=r'potential $b(x)$')
aS.axhline(R['muF'], color=RED, ls='--', lw=1, label=r'midgap energy $\mu_F$')
tauv = np.linspace(0.05, 0.95, 10)
xt = [float(np.interp(t, R['tau'], np.arange(1, N + 1) / N)) for t in tauv]
aS.plot(xt, np.full(len(xt), R['muF']), 'v', color=RED, ms=3.5, label='equal travel-time steps')
aS.plot([pr.tm, pr.tp], [R['muF'], R['muF']], 'o', color=RED, ms=3.5)
aS.axvline(xc, color=GREY, ls=':', lw=.9)
aS.text(xc / 2, 5.6, 'subsystem $A$', ha='center', color=BLUE, fontsize=8)
aS.text(xc + .01, 5.6, 'cut', ha='left', color=GREY, fontsize=8)
aS.annotate('', xy=(pr.tp, -1.55), xytext=(pr.tm, -1.55), arrowprops=dict(arrowstyle='<->', color=GREY, lw=.8))
aS.text(.5, -1.45, 'allowed orbit', ha='center', va='bottom', fontsize=8)
aS.annotate('turning point', xy=(pr.tp, R['muF']), xytext=(.9, -1.0), ha='center', fontsize=8,
            arrowprops=dict(arrowstyle='->', color=GREY, lw=.7))
aS.set(xlim=(0, 1), ylim=(-2.2, 6.4), xlabel=r'position $x=n/N$', ylabel='single-particle energy',
       title='Slowing near the turning points')
aS.legend(loc='upper center', fontsize=8, bbox_to_anchor=(.62, .93))
C.label(aS, '(a)', x=-.1)

# (b)
xs_b = np.arange(1, n0 + 1) / N
aW.plot(xs_b, w, color=BLUE, lw=1.4, label=r'travel-time weight $\Omega_T^{-1}g$')
aW.plot(xs_b, ramp, color=ORANGE, ls='--', lw=1.2, label='local BW ramp (same slope at cut)')
aW.axvspan(0, pr.tm, color=GREY, alpha=.10, lw=0)
aW.text(pr.tm / 2, 6, 'forbidden', fontsize=8, color=GREY, ha='center')
aW.axvline(xc, color=GREY, ls=':', lw=.9)
aW.set(xlim=(0, xc + .02), ylim=(0, 1.05 * max(w.max(), ramp.max())), xlabel=r'position $x$ in subsystem $A$',
       ylabel=r'weight $g/\Omega_T$', title='The weight follows the orbit')
aW.legend(loc='upper left', bbox_to_anchor=(.17, 1), fontsize=8)
C.label(aW, '(b)', x=-.1)

# (c)
j = np.arange(len(exw)) - int(np.sum(exw < 0))
aL.axhline(0, color=GREY, lw=.5)
aL.plot(j, exw, 'o', color=BLACK, ms=3.2, label=r'exact entanglement energies $e_j$')
aL.plot(j, prw[paired], 'o', mfc='none', mec=RED, ms=6.0, mew=.9, label=r'travel-time prediction $2\pi x_r$')
aL.set(xlim=(j.min() - .7, j.max() + .7), ylim=(-EW - .8, EW + .8), xlabel='level index relative to $e=0$',
       ylabel=r'entanglement energy $e$', title='Level by level, no fitted parameter')
aL.legend(loc='upper left', fontsize=8, handletextpad=.5)
aL.text(.97, .05, f'max. travel-time error {err.max():.2f}', transform=aL.transAxes, ha='right', fontsize=8)
C.label(aL, '(c)', x=-.1)

# (d)
for Nv, col, mk in ((1000, BLUE, 'o'), (4000, RED, '^')):
    r = var[Nv]
    aV.plot(r['x0'], r['V'], mk, mfc='none', mec=col, ms=3.2, label=f'exact, $N={Nv}$')
    aV.plot(r['xs'], r['curve'], color=col, lw=.9)
aV.axvline(xc, color=GREY, ls=':', lw=.9)
aV.text(.5, .2, 'lines: orbit prediction', transform=aV.transAxes, ha='center', fontsize=8)
aV.set(xlim=(0, 1), ylim=(-.015, .6), xlabel=r'cut position $x_0$', ylabel=r'number variance $V$',
       title='The whole orbit fixes the constants')
aV.legend(loc='center', bbox_to_anchor=(.5, .48), fontsize=8)
C.label(aV, '(d)', x=-.1)
C.save(fig, 'w1_physical_picture.pdf')
print(f'runtime {time.time() - t0:.1f} s')
ck.finish('physical-picture figure; numerical illustration of res:tt, thm:cbglobal, cor:ttvar')
