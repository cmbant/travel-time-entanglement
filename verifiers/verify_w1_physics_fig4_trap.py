#!/usr/bin/env python3
"""Public Figure 5: the Airy edge replaces the orbit law (the trap geometry and the orbit variance sweep moved to
Figure 1, verify_w1_physics_fig0_picture.py).

The chain is a=1, b=4(2n/N-1)^2, mu=0. The edge zoom shows every computed cut for N=1000 and 8000, resolving the Airy oscillations.
The full residual, symmetry, mesoscopic and Krawtchouk checks are retained unplotted.
Bulk: cor:ttvar; edge limit: thm:edge; finite-size crossover: numerical illustration.
"""
# log: verify_w1_physics_fig4_trap.txt
import math
import time

import numpy as np
from scipy.integrate import quad
from scipy.interpolate import CubicSpline
from scipy.linalg import eigh_tridiagonal

import w1_figcommon as C
from w1_figcommon import Orbit
from w1_figcommon import BLACK, BLUE, GAMMA, GREEN, GREY, ORANGE, PURPLE, RED, SKY, plt

t0_run = time.time()
ck = C.Checker()
V0, MU0 = 4.0, 0.0
SIZES = (1000, 2000, 4000, 8000)
COL = {1000: SKY, 2000: GREEN, 4000: BLUE, 8000: RED}
TWO_PI2 = 2 * math.pi ** 2


# ------------------------------------------------------------------------------------------------- travel time
def trap_data(N):
    return C.trap_data(N, V0, MU0)


def asym(u):
    """large-|u| form of the Airy variance (u < 0): [3/2 log|u| + log 8 + 1 + gamma_E]/(2 pi^2)."""
    return (1.5 * np.log(np.abs(u)) + math.log(8) + 1 + GAMMA) / TWO_PI2


# ------------------------------------------------------------------------------------------------- Airy spline
print('== Airy variance on a grid')
ugrid = np.concatenate([np.arange(-68, -12, 1.0), np.arange(-12, 5.01, 0.05)])
vai = np.array([C.airy_variance(u)[0] for u in ugrid])
airy_spline = CubicSpline(ugrid, vai)
for uu in (-60.0, -30.0):
    d = float(airy_spline(uu) - asym(uu))
    print(f'     V_Ai({uu:.0f}) = {float(airy_spline(uu)):.5f}, large-|u| form {asym(uu):.5f}, difference {d:+.2e}')
ck('Airy variance at u = -60 equals (3/2 log|u| + log 8 + 1 + gamma_E)/(2 pi^2) to 2e-3 (the bulk formula as d << N)',
   abs(airy_spline(-60.0) - asym(-60.0)) < 2e-3)
ck('Airy variance: mean number sum eigenvalues -> (2/(3 pi))|u|^(3/2) at u = -30 to 1e-3',
   abs(C.airy_variance(-30.0)[1] - 2 / (3 * math.pi) * 30 ** 1.5) < 1e-3)

# oscillations of the Airy variance: maxima where the mean number Tr K_u beyond the cut is near a half-integer
uo = np.arange(-12, -0.5, 0.05)
vo = np.array([C.airy_variance(x) for x in uo])
pk = [i for i in range(1, len(uo) - 1) if vo[i, 0] > vo[i - 1, 0] and vo[i, 0] > vo[i + 1, 0]]
print('     Airy variance maxima (u, Tr K_u): ' + ', '.join(f'({uo[i]:.2f}, {vo[i, 1]:.2f})' for i in pk))
ck('Airy variance on -12 < u < -0.5: at least 8 local maxima, each with Tr K_u within 0.1 of a half-integer (caption)',
   len(pk) >= 8 and all(abs(vo[i, 1] - np.floor(vo[i, 1]) - 0.5) < 0.1 for i in pk))

# ------------------------------------------------------------------------------------------------- trap sweep
print('== harmonic trap, N = ' + ', '.join(map(str, SIZES)))
res = {}
for N in SIZES:
    U, k, muF = trap_data(N)
    orb = C.trap_orbit(muF, V0)
    xp = orb.xp
    nt = xp * N
    ell = (1 / (4 * V0 * (2 * xp - 1) / N)) ** (1 / 3)
    cuts = set(int(round(f * N)) for f in np.arange(0.03, 0.971, 0.02))
    cuts |= set(range(int(nt - 12 * ell), int(nt + 4 * ell) + 1))
    cuts |= set(range(int(nt - 68 * ell), int(nt - 12 * ell), 3))
    for th in (0.6, 0.7, 0.8):
        cuts.add(int(round(nt - N ** th)))
    # b_n is symmetric under n -> N-n. A cut after n0 therefore reflects
    # to the cut after N-n0-1 (the physical cut coordinate is n0+1/2).
    cuts |= {int(0.3 * N), N - int(0.3 * N) - 1}
    cuts = sorted(c for c in cuts if 10 < c < N - 10)
    var = C.prefix_variance(U, cuts)
    n0 = np.array(cuts)
    x0 = (n0 + 0.5) / N
    u = (n0 + 0.5 - nt) / ell
    V = np.array([var[c] for c in cuts])
    inside = (x0 < xp - 1e-6) & (x0 > orb.xm + 1e-6)
    bulk = np.full(len(cuts), np.nan)
    bulk[inside] = [(orb.Lambda(x, N) + 1 + GAMMA) / TWO_PI2 for x in x0[inside]]
    res[N] = dict(n0=n0, x0=x0, u=u, V=V, bulk=bulk, ell=ell, nt=nt, k=k, orb=orb, muF=muF)
    print(f'  N={N}: k={k}, mu_F={muF:+.2e}, x_+={xp:.4f}, n_t={nt:.1f}, ell={ell:.3f}, T_orb={orb.T:.6f} '
          f'({len(cuts)} cuts, {time.time() - t0_run:.0f} s)')

# the T_orb constant and mu-independence of the formula's structure
ck('orbit time T_orb = int dx/v between the turning points is independent of N (mu_F -> 0): 0.4635 to 1e-3',
   all(abs(res[N]['orb'].T - 0.46352) < 1e-3 for N in SIZES))

# bulk window: cuts at least 30 Airy lengths from x_+ (and the mirror image x_-); comparison against the formula
print('== bulk formula: V_L - [Lambda + 1 + gamma_E]/(2 pi^2)')
err_bulk = {}
for N in SIZES:
    r = res[N]
    left_mirror = np.minimum(r['x0'] - (1 - r['orb'].xp), r['orb'].xp - r['x0']) * N / r['ell']   # distance to nearer turning point / ell
    sel = (left_mirror > 30) & np.isfinite(r['bulk'])
    d = (r['V'] - r['bulk'])[sel]
    err_bulk[N] = np.max(np.abs(d))
    ic = np.argmin(abs(r['x0'] - 0.5))
    print(f'  N={N}: max|diff| over cuts >= 30 ell from a turning point = {err_bulk[N]:.2e}; at the centre {r["V"][ic] - r["bulk"][ic]:+.1e}')
ck('bulk formula with the orbit travel time: max error over cuts >= 30 ell from a turning point <= 2.5e-3 for every N',
   max(err_bulk.values()) < 2.5e-3,
   ', '.join(f'N={N}: {err_bulk[N]:.1e}' for N in SIZES))
ck('caption: orbit residual < 1.4e-3 at N=8000 for cuts at least 30 edge lengths from either turning point', err_bulk[8000] < 1.4e-3)

# negative control: F/2 (the effective length halved) is a visible constant offset log 2/(2 pi^2)
r = res[8000]
cen = np.abs(r['x0'] - 0.5) < 0.2
ctrl = (r['V'] - (r['bulk'] - math.log(2) / TWO_PI2))[cen]
ck('negative control: with F replaced by F/2 the residual is log(2)/(2 pi^2) = 0.0351 (rejected: > 0.03 on |x0 - 1/2| < 0.2, N=8000)',
   np.min(ctrl) > 0.03, f'min residual {np.min(ctrl):.4f}')
# Reflection of the cut: the omitted site n=0 is deep in the forbidden region,
# so the finite chain differs from its reflected version only exponentially.
rr = res[4000]
i, j = int(np.where(rr['n0'] == 1200)[0][0]), int(np.where(rr['n0'] == 2799)[0][0])
ck('cut reflection: V_L(1200) = V_L(2799) to 1e-8 at N=4000', abs(rr['V'][i] - rr['V'][j]) < 1e-8,
   f"V(1200)={rr['V'][i]:.5f}, V(2799)={rr['V'][j]:.5f}")

# edge: lattice vs Airy vs bulk
print('== right edge in the Airy variable u = (n0 + 1/2 - n_t)/ell')
edge_err = {}
for N in SIZES:
    r = res[N]
    vA = airy_spline(np.clip(r['u'], ugrid[0], ugrid[-1]))
    r['airy'] = vA
    m = (r['u'] > -6) & (r['u'] < 3)
    edge_err[N] = np.max(np.abs((r['V'] - vA)[m]))
    print(f'  N={N}: max |V_L - V_Ai| over -6 < u < 3 = {edge_err[N]:.2e}')
ck('Airy law: max |V_L - Tr K_u(1-K_u)| over -6 < u < 3 is <= 1.2e-2 at N=1000 and <= 5e-3 at N=8000, decreasing with N',
   edge_err[1000] < 1.2e-2 and edge_err[8000] < 5e-3 and edge_err[8000] < edge_err[1000], ', '.join(f'N={N}: {edge_err[N]:.1e}' for N in SIZES))
r = res[8000]
ub = -3.0
ib = np.argmin(abs(r['u'] - ub))
bulk_at = r['bulk'][ib]
ck('where the bulk formula fails: at u = -3 (N=8000) it is off by more than 1e-2 while the Airy variance is within 5e-3',
   abs(r['V'][ib] - bulk_at) > 1e-2 and abs(r['V'][ib] - r['airy'][ib]) < 5e-3,
   f"u={r['u'][ib]:.2f}: V={r['V'][ib]:.5f}, bulk={bulk_at:.5f}, Airy={r['airy'][ib]:.5f}")
# crossover: mean errors of the two formulas in windows of u
m1 = (r['u'] > -45) & (r['u'] < -12) & np.isfinite(r['bulk'])
m2 = (r['u'] > -2.5) & (r['u'] < 2.0)
mean_b1, mean_a1 = np.mean(np.abs(r['V'] - r['bulk'])[m1]), np.mean(np.abs(r['V'] - r['airy'])[m1])
print(f'  N=8000, -45 < u < -12: mean |V-bulk| = {mean_b1:.2e}, mean |V-Airy| = {mean_a1:.2e}; at the edge the Airy variance is the accurate one')
ck('crossover (N=8000): the bulk formula is the closer one on -45 < u < -12 (the Airy variance drifts by the O(d/N) distortion of the layer)', mean_b1 < mean_a1)
ck('crossover (N=8000): and the Airy variance is accurate (<= 5e-3) on -2.5 < u < 2 where the bulk formula is not defined or is off by > 1e-2 at u = -3',
   np.max(np.abs(r['V'] - r['airy'])[m2]) < 5e-3)

osc=(r['u']>-4.5)&(r['u']<-1)
amp_airy=np.max(np.abs(r['airy']-asym(r['u']))[osc]); err_airy=np.max(np.abs(r['V']-r['airy'])[osc])
ck('N=8000, -4.5 < u < -1: the data follow the Airy oscillation about the smooth near-edge law (Airy error < 1/3 of the oscillation)',
   err_airy<amp_airy/3,f'oscillation {amp_airy:.3f}, |V-Airy| {err_airy:.3f}')
m3 = (r['u'] > -10) & (r['u'] < -4) & np.isfinite(r['bulk'])
best = np.minimum(np.abs(r['V'] - r['bulk']), np.abs(r['V'] - r['airy']))[m3]
print(f'  N=8000, -10 < u < -4: max over cuts of min(|V-bulk|, |V-Airy|) = {np.max(best):.2e}; max|V-bulk| = {np.max(np.abs(r["V"] - r["bulk"])[m3]):.2e}, max|V-Airy| = {np.max(np.abs(r["V"] - r["airy"])[m3]):.2e}')
ck('overlap window (N=8000, -10 < u < -4): the better of the two formulas is within 5e-3 of V_L at every cut', np.max(best) < 5e-3)

for lo, hi in ((-45, -30), (-30, -20), (-20, -12), (-12, -8), (-8, -4)):
    mb_ = (r['u'] > lo) & (r['u'] <= hi) & np.isfinite(r['bulk'])
    print(f'     N=8000, {lo} < u <= {hi}: mean |V-bulk| = {np.mean(np.abs(r["V"] - r["bulk"])[mb_]):.2e}, mean |V-Airy| = {np.mean(np.abs(r["V"] - r["airy"])[mb_]):.2e}')
# mesoscopic cuts d = N^theta: coefficient (3 theta - 1)/(4 pi^2) of log N
print('== mesoscopic cuts d = n_t - n0 = N^theta')
for th in (0.6, 0.7, 0.8):
    vals, lam = [], []
    for N in (1000, 8000):
        r = res[N]
        i = np.argmin(abs(r['n0'] - round(r['nt'] - N ** th)))
        vals.append(r['V'][i])
        d = r['nt'] - (r['n0'][i] + 0.5)
        lam.append(d)
    dv = vals[1] - vals[0]
    pred = (3 * th - 1) / (4 * math.pi ** 2) * math.log(8)
    # exact bulk-formula increment at the same two cuts
    bb = [res[N]['bulk'][np.argmin(abs(res[N]['n0'] - round(res[N]['nt'] - N ** th)))] for N in (1000, 8000)]
    print(f'  theta={th}: V(8000) - V(1000) = {dv:+.4f}; (3 theta - 1) log(8)/(4 pi^2) = {pred:+.4f}; bulk-formula increment {bb[1] - bb[0]:+.4f}')
    ck(f'theta={th}: increment of V_L over N=1000 -> 8000 equals the bulk-formula increment to 4e-3', abs(dv - (bb[1] - bb[0])) < 4e-3)
    if th < 0.75:
        ck(f'theta={th}: and is not the increment log(8)/(2 pi^2) = 0.105 of a coefficient that stays 1/(2 pi^2)', abs(dv - math.log(8) / TWO_PI2) > 0.02)

# ------------------------------------------------------------------------------------------------- Krawtchouk
print('== Krawtchouk chain (theorem T48.1 of a research note): V_L vs Lambda = log(4 N (a b)^(3/2)/(w a(x0)))')
p, q, c = 0.3, 0.7, 0.5
Bk = lambda x: p + (1 - 2 * p) * x
Ak = lambda x: math.sqrt(p * q * x * (1 - x))
al, be = Bk(c) - 2 * Ak(c), Bk(c) + 2 * Ak(c)
korb = Orbit(Ak, Bk, c, al, be)
kr = {}
for N in (1000, 2000, 4000):
    n = np.arange(N + 1)
    d = (p * (N - n) + q * n) / N
    e = np.sqrt(p * q * (n[:-1] + 1) * (N - n[:-1])) / N
    Np = N + 1
    k = int(round(c * Np))
    _, U = eigh_tridiagonal(d, e, select='i', select_range=(0, k - 1))
    fr = np.arange(0.05, 0.951, 0.025)
    x0t = al + fr * (be - al)
    n0 = sorted(set(int(x * Np - 0.5) + 1 for x in x0t))          # block = sites 0..n0-1
    var = C.prefix_variance(U, n0)
    xs = np.array([n_ / Np for n_ in n0])
    Vk = np.array([var[n_] for n_ in n0])
    a_, b_, w_ = xs - al, be - xs, be - al
    lam_closed = np.log(4 * Np * (a_ * b_) ** 1.5 / (w_ * np.array([Ak(x) for x in xs])))
    lam_quad = np.array([korb.Lambda(x, Np) for x in xs])
    kr[N] = dict(pos=(xs - al) / w_, V=Vk, pred=(lam_closed + 1 + GAMMA) / TWO_PI2)
    print(f'  N={N}: max|Lambda_quad - Lambda_closed| = {np.max(np.abs(lam_quad - lam_closed)):.1e}; '
          f'max|V - pred| = {np.max(np.abs(Vk - kr[N]["pred"])):.2e} over cut fractions 0.05..0.95')
    ck(f'Krawtchouk N={N}: the orbit-travel-time Lambda (quadrature) equals the closed form of T48.1 / T24.2 to 1e-6',
       np.max(np.abs(lam_quad - lam_closed)) < 1e-6)
ck('Krawtchouk: |V_L - (Lambda + 1 + gamma_E)/(2 pi^2)| <= 2e-3 (N=1000) and <= 6e-4 (N=4000) for cut fractions 0.2..0.8 of the band',
   max(np.max(np.abs((kr[1000]['V'] - kr[1000]['pred'])[(kr[1000]['pos'] > .2) & (kr[1000]['pos'] < .8)])), 0) < 2e-3
   and np.max(np.abs((kr[4000]['V'] - kr[4000]['pred'])[(kr[4000]['pos'] > .2) & (kr[4000]['pos'] < .8)])) < 6e-4)

# ------------------------------------------------------------------------------------------------- public figure
C.style()
plt.rcParams.update({'font.size':9,'axes.labelsize':9,'axes.titlesize':9,
                     'legend.fontsize':7.5,'xtick.labelsize':8,'ytick.labelsize':8})
fig=plt.figure(figsize=(4.6,2.85))
aE=fig.add_axes([.13,.17,.84,.73])
cols={1000:BLUE,4000:BLUE,8000:RED};mks={1000:'o',4000:'s',8000:'^'}
ug=np.linspace(-12,3,1201)
aE.plot(ug,airy_spline(ug),color=BLACK,lw=1.4,zorder=4,label='Airy-kernel limit')
ua=np.linspace(-12,-.3,200)
aE.plot(ua,asym(ua),color=GREEN,ls='--',lw=1.1,zorder=5,label='large-negative-$u$ asymptote')
# Every computed cut in the window (one per lattice site): the oscillations of the Airy variance are
# resolved by the data, which sparse markers would hide.
for N in (1000,8000):
 r=res[N];sel=(r['u']>=-12)&(r['u']<=3)
 ck(f'N={N}: the edge panel includes every bond in its displayed range',
    np.array_equal(r['n0'][sel], np.arange(r['n0'][sel][0], r['n0'][sel][-1] + 1)))
 aE.plot(r['u'][sel],r['V'][sel],mks[N],mfc='none',mec=cols[N],ms=2.4,mew=.6,zorder=6,label=f'$N={N}$')
aE.axvspan(0,3,color=GREY,alpha=.08,lw=0)
aE.axvline(0,color=GREY,ls=':',lw=.7)
aE.text(1.5,.39,'Outside cloud',ha='center',fontsize=8,color=GREY)
aE.set(xlim=(-12,3),ylim=(-.01,.43),xlabel=r'edge distance $u=(n_0+1/2-n_t)/\ell_{\rm e}$',
       ylabel=r'number variance $V$',title='A different law at the edge')
aE.legend(loc='lower left',fontsize=8,frameon=False)
C.save(fig,'w1_trap_cut_sweep.pdf')
print(f'runtime {time.time()-t0_run:.1f} s')
ck.finish('orbit-to-Airy crossover illustrated; quantitative residual and Krawtchouk checks unplotted')
