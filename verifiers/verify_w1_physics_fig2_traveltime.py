#!/usr/bin/env python3
"""Public Figure 3: entanglement energies and mode overlap on one smooth chain.

The physical example is a=1+0.3 sin^2(2 pi n/N), b=0.3 cos(n/N), mu=0.2, central cut.
Energy errors (|e|<=12) are compared with a linear ramp of the same slope at the cut, without fitting.
The mode mismatch (|e|<=8) uses the best overlap with any candidate mode, independently of energy.
The old smooth/kink/noise commutator and level-residual regressions remain unplotted.
"""
# log: verify_w1_physics_fig2_traveltime.txt
import math
import time

import numpy as np

import w1_figcommon as C
from w1_figcommon import BLACK, BLUE, GREEN, GREY, ORANGE, PURPLE, RED, SKY, plt

t_run = time.time()
ck = C.Checker()
Ls = (100, 200, 400, 800, 1600)
nu = lambda e: 1 / (1 + np.exp(np.clip(e, -700, 700)))

print('== sweep over L: commutator norms')
tt, lin = {}, {}
for kind in ('S', 'G', 'K', 'N2', 'N15'):
    rows = []
    for L in Ls:
        a, b, mu, n0, nJ = C.chain_sharp(L, kind)
        d = C.tt_setup(a, b, mu, n0)
        T, P = d['T'], d['P']
        Z = T @ P - P @ T
        full = np.linalg.norm(Z, 2)
        blk = np.linalg.norm(Z[:n0, :n0], 2) / abs(d['Om'])
        rows.append(dict(L=L, full=full, ratio=blk * math.log(L * d['F']) / math.pi, d=d if L == 1600 else None))
    tt[kind] = rows
    print(f'  {kind}: ||[T,P]|| L^2 =', ', '.join(f"{r['full'] * r['L'] ** 2:.3f}" for r in rows))
for name, chf in (('G', lambda L: C.chain_sharp(L, 'G')[:4]), ('H', lambda L: C.chain_cb(L, 'H'))):
    rows = []
    for L in Ls:
        a, b, mu, n0 = chf(L)
        d = C.tt_setup(a, b, mu, n0, linear=True)
        T, P = d['T'], d['P']
        blk = np.linalg.norm((T @ P - P @ T)[:n0, :n0], 2) / abs(d['Om'])
        rows.append(dict(L=L, ratio=blk * math.log(L * d['F']) / math.pi))
    lin[name] = rows
    print(f'  linear ramp, chain {name}: commutator / level spacing =', ', '.join(f"{r['ratio']:.3f}" for r in rows))

for kind in ('S', 'G', 'K', 'N2'):
    rt = np.array([r['ratio'] for r in tt[kind]])
    print(f'  travel-time profile, chain {kind}: commutator / level spacing =', ', '.join(f'{x:.2e}' for x in rt),
          '; times L/log L:', ', '.join(f'{x * L / math.log(L):.2e}' for x, L in zip(rt, Ls)))

# (b) assertions as in verify_w1_cb_commutator_sharp.py
Larr = np.array(Ls, float)
for kind in ('S', 'G', 'K', 'N2'):
    c = np.array([r['full'] for r in tt[kind]])
    slope = np.polyfit(np.log(Larr[1:]), np.log(c[1:]), 1)[0]
    ck(f'chain {kind}: ||[T,P]|| L^2 <= 0.5 for all L and fitted exponent in [-2.3, -1.8] (prop:ttcomm, (S_2) case)', np.all(c * Larr ** 2 < 0.5) and -2.3 < slope < -1.8,
       f'exponent {slope:.2f}; max ||[T,P]|| L^2 = {np.max(c * Larr ** 2):.3f}')
c15 = np.array([r['full'] for r in tt['N15']])
ck('chain N15 (noise L^-3/2, violates (S_2) everywhere): ||[T,P]|| L^2 <= 2, i.e. O(L^-2) numerically (prop:ttcomm guarantees only C(L^-2 + L^-1 V) with V ~ L^-1/2)', np.all(c15 * Larr ** 2 < 2.0),
   f'||[T,P]|| L^2 = ' + ', '.join(f'{x:.2f}' for x in c15 * Larr ** 2))

# (c) assertions: travel-time profile vs linear ramp
ratio_tt = {k: np.array([r['ratio'] for r in tt[k]]) for k in tt}
ratio_lin = {k: np.array([r['ratio'] for r in lin[k]]) for k in lin}
ck('travel-time commutant: commutator/level spacing <= 1e-3 at L = 1600 and falls by a factor >= 5 from L = 100 to 1600 (chains S, G, K, N2)',
   all(ratio_tt[k][-1] < 1e-3 and ratio_tt[k][0] > 5 * ratio_tt[k][-1] for k in ('S', 'G', 'K', 'N2')),
   ', '.join(f'{k}: {ratio_tt[k][0]:.1e} -> {ratio_tt[k][-1]:.1e}' for k in ('S', 'G', 'K', 'N2')))
ck('linear ramp (rem:centrallaw): commutator/level spacing >= 0.2 at L = 1600 and does not decrease with L, chains G and H',
   all(ratio_lin[k][-1] > 0.2 and np.all(np.diff(ratio_lin[k]) > 0) for k in lin), ', '.join(f'{k}: ' + ' '.join(f'{x:.2f}' for x in ratio_lin[k]) for k in lin))
ck('the ramp is worse by a factor >= 1e3 than the travel-time profile at L = 1600 (chain G)', ratio_lin['G'][-1] > 1e3 * ratio_tt['G'][-1],
   f"{ratio_lin['G'][-1] / ratio_tt['G'][-1]:.1e}")

# (a) profiles at L = 1600
prof = {}
for kind in ('G', 'K', 'N15'):
    d = tt[kind][-1]['d']
    N, n0 = d['N'], d['n0']
    ghat = d['g'] / (math.pi * math.sin(math.pi * d['tc']) * d['dl'] * N)
    prof[kind] = (np.arange(1, N + 1) / N, ghat, (n0 + 0.5) / N)
    ramp = ((n0 + 0.5) - np.arange(1, N + 1)) / N
    near = np.abs(np.arange(1, N + 1) - n0) < 20
    print(f'  {kind}: |g_hat - ramp| within 20 sites of the cut: {np.max(np.abs(ghat - ramp)[near]):.1e}; far end g_hat(x=1) = {ghat[-1]:.3f}, ramp {ramp[-1]:.3f}')
    ck(f'profile {kind}: unit slope at the cut, g_hat = (x_c - x)(1 + O(distance)) to 5e-4 within 20 sites', np.max(np.abs(ghat - ramp)[near]) < 5e-4)
    ck(f'profile {kind}: g is not the ramp at distance O(1): |g_hat - ramp| >= 0.01 somewhere on the chain', np.max(np.abs(ghat - ramp)) > 0.01,
       f'{np.max(np.abs(ghat - ramp)):.3f}')

# (d), (e), (f): logits, calibration; chain S = A
print('== logits against 2 pi x_r and calibration, chain S, |e| <= 20')
dev, calib, store = {}, {}, {}
for L in (400, 800, 1600):
    d = tt['S'][Ls.index(L)]['d'] if L == 1600 else None
    if d is None:
        a, b, mu, n0, _ = C.chain_sharp(L, 'S')
        d = C.tt_setup(a, b, mu, n0)
    n0 = d['n0']
    Ah = d['A'] / d['Om']
    x, U = np.linalg.eigh(Ah)
    Cm = d['P'][:n0, :n0]
    lam, Vc = np.linalg.eigh(Cm)
    e = C.logits(lam)
    ex = 2 * math.pi * x
    ew, exw = e[np.abs(e) <= 20], ex[np.abs(ex) <= 20]
    m = min(len(ew), len(exw))
    cnt_ok = len(ew) == len(exw)
    df = ew - exw if cnt_ok else np.full(m, np.nan)
    lu = np.einsum('ij,jk,ki->i', U.T, Cm, U)
    wsel = np.abs(ex) <= 20
    res_c = np.abs(lu[wsel] - nu(ex[wsel]))
    store[L] = dict(d=d, Cm=Cm, Vc=Vc, lam=lam, U=U, x=x, ew=ew, exw=exw, df=df, lu=lu[wsel], exs=ex[wsel], res_c=res_c)
    print(f'  L={L}: {len(ew)} logits and {len(exw)} values 2 pi x_r in |.| <= 20; max|e_j - 2 pi x_j| = {np.max(np.abs(df)):.2e}; '
          f'max|<u,Cu> - nu(2 pi x)| = {np.max(res_c):.2e} (|2 pi x| <= 6: {np.max(res_c[np.abs(ex[wsel]) <= 6]):.2e})')
ck('equal numbers of logits and of 2 pi x_r in |.| <= 20 (L = 400, 800, 1600)', all(len(store[L]['ew']) == len(store[L]['exw']) for L in store))
mx = {L: np.max(np.abs(store[L]['df'])) for L in store}
ck('caption: sorted-energy residuals < 4.6e-3, 1.8e-3, 6.4e-4 at L = 400, 800, 1600',
   all(mx[L] < bound for L, bound in ((400, 4.6e-3), (800, 1.8e-3), (1600, 6.4e-4))))
ck('caption: calibration residual < 3.5e-6 at L = 1600 throughout |2 pi x| <= 20',
   np.max(store[1600]['res_c']) < 3.5e-6)
ck('thm:cbglobal: max |e_j - 2 pi x_j| over |e| <= 20 is <= 3e-2 at L = 400 and <= 1e-2 at L = 1600, decreasing', mx[400] < 3e-2 and mx[1600] < 1e-2 and mx[1600] < mx[400],
   ', '.join(f'L={L}: {mx[L]:.1e}' for L in mx))
mc = {L: np.max(store[L]['res_c'][np.abs(store[L]['exs']) <= 6]) for L in store}
ck('thm:ttcal: |<u,Cu> - nu(2 pi x)| <= 1e-2 for |2 pi x| <= 6 at L = 1600, decreasing from L = 400', mc[1600] < 1e-2 and mc[1600] < mc[400],
   ', '.join(f'L={L}: {mc[L]:.1e}' for L in mc))
ck('negative control: the calibration without the logistic law (nu(2 pi x) replaced by nu(pi x)) is off by >= 0.05', np.max(np.abs(store[1600]['lu'] - nu(0.5 * store[1600]['exs']))) > 0.05)

# ------------------------------------------------------------------------------------------------- mode comparison
mode_error = {'travel time': [], 'linear ramp': []}
energy_error = {}   # (name, L) -> (exact e_j, predicted - exact) for |e_j| <= 12
for L in (400,800,1600):
 s=store[L]; d=s['d']; n=d['n0']
 es=np.log((1-s['lam'].clip(1e-15,1-1e-15))/s['lam'].clip(1e-15,1-1e-15))
 sel=np.flatnonzero(abs(es)<=8)
 g=n+.5-np.arange(1,L+1)
 H=d['Y']-d['muF']*np.eye(L)
 Tramp=g[:,None]*H+H*g[None,:]
 Aramp=Tramp[:n,:n]/(2*np.sin(d['th'][n-1])*Tramp[n-1,n-2])
 xr,Ur=np.linalg.eigh(Aramp)
 for name,x,U in [('travel time',s['x'],s['U']),('linear ramp',xr,Ur)]:
  win=np.sort(es[abs(es)<=12]); near=np.array([np.argmin(abs(2*np.pi*x-v)) for v in win])
  ck(f'energy matching {name}, L={L}: distinct nearest-energy matches for |e| <= 12',len(set(near))==len(near))
  energy_error[name,L]=(win,2*np.pi*x[near]-win)
  overlaps = np.abs(s['Vc'][:, sel].T @ U)**2
  inds = np.argmax(overlaps, axis=1)
  ck(f'mode matching {name}, L={L}: distinct best-overlap matches', len(set(inds)) == len(inds))
  error = float(np.max(np.maximum(0, 1 - np.max(overlaps, axis=1))))
  mode_error[name].append(error)
  print(f'  max central mode mismatch, {name}, L={L}: {error:.2e}')
ck('travel-time modes: mismatch below 1e-7 for |e| <= 8 and decreases with size',
   max(mode_error['travel time'])<1e-7 and mode_error['travel time'][-1]<mode_error['travel time'][0])
ck('linear-ramp modes: mismatch above 1e-2 at all three sizes',min(mode_error['linear ramp'])>1e-2)

eT={L:np.max(abs(energy_error['travel time',L][1])) for L in (400,800,1600)}
eR={L:np.max(abs(energy_error['linear ramp',L][1])) for L in (400,800,1600)}
print('  max |2 pi x - e| over |e| <= 12, travel time:',', '.join(f'L={L}: {eT[L]:.1e}' for L in eT))
print('  max |2 pi x - e| over |e| <= 12, linear ramp:',', '.join(f'L={L}: {eR[L]:.2f}' for L in eR))
ck('travel-time energies: max error over |e| <= 12 below 1e-3 at every size and decreasing (thm:cbglobal)',
   max(eT.values())<1e-3 and eT[1600]<eT[800]<eT[400])
ck('linear ramp with the slope matched at the cut (no fit): max energy error over |e| <= 12 above 0.3 at every size, not decreasing (wrong spacing)',
   min(eR.values())>0.3 and eR[1600]>0.8*eR[400])
ck('ramp energy errors grow with |e| (a wrong scale, rem:centrallaw): error at the outermost level exceeds 5 times that at the innermost (L=1600)',
   (lambda w,d: abs(d[np.argmax(abs(w))])>5*abs(d[np.argmin(abs(w))]))(*energy_error['linear ramp',1600]))

# ------------------------------------------------------------------------------------------------- public figure
C.style()
plt.rcParams.update({'font.size':9,'axes.labelsize':9,'axes.titlesize':9,
                     'legend.fontsize':7.5,'xtick.labelsize':8,'ytick.labelsize':8})
fig=plt.figure(figsize=(C.W2,2.8))
gs=fig.add_gridspec(1,2,wspace=.32,left=.075,right=.985,top=.84,bottom=.19)
aC,aM=[fig.add_subplot(gs[j]) for j in range(2)]
# The profile comparison (travel-time weight vs local BW ramp) is panel (b) of Fig. 1 (verify_w1_physics_fig0_picture.py).

for L,col in ((400,SKY),(800,BLUE),(1600,BLACK)):
 w_,d_=energy_error['travel time',L]
 aC.plot(w_,abs(d_),'o',mfc='none',mec=col,ms=3.5,label=f'$N={L}$')
w_,d_=energy_error['linear ramp',1600]
aC.plot(w_,abs(d_),'s',mfc='none',mec=ORANGE,ms=3.5)
aC.text(0,1.2,'local BW ramp ($N=1600$)',ha='center',va='bottom',fontsize=7.5,color=ORANGE)
aC.set(yscale='log',xlim=(-12.5,12.5),ylim=(3e-6,20),xlabel=r'exact entanglement energy $e_j$',
       ylabel=r'energy error $|2\pi x_r-e_j|$',title='Correct level spacing')
aC.legend(loc='center',bbox_to_anchor=(.5,.47),ncol=3,fontsize=6.5,title='travel time',title_fontsize=7,
          frameon=False,handletextpad=.2,columnspacing=.8)
C.label(aC,'(a)',x=-.12)

for name,col,mk,ls in [('travel time',BLUE,'o','-'),('linear ramp',ORANGE,'s','--')]:
 aM.plot((400,800,1600),mode_error[name],marker=mk,color=col,mfc='none',ls=ls,label=('local BW ramp' if name == 'linear ramp' else name))
aM.set(xscale='log',yscale='log',xticks=[400,800,1600],xticklabels=['400','800','1600'],
       ylim=(1e-11,.2),xlabel=r'number of sites $N$',ylabel='largest mode mismatch',
       title='Correct spatial modes')
from matplotlib.ticker import NullLocator
aM.xaxis.set_minor_locator(NullLocator())
aM.legend(loc='lower left',fontsize=8)
C.label(aM,'(b)',x=-.13)
C.save(fig,'w1_traveltime_hamiltonian.pdf')
print(f'runtime {time.time()-t_run:.1f} s')
ck.finish('one smooth-chain illustration; mode-overlap comparison numerical; stress tests retained in log only')
