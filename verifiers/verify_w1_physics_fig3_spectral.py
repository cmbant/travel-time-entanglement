#!/usr/bin/env python3
"""Public Figure 4: digamma spacing curvature and the entanglement spectral flow with filling.

Use the same smooth hopping profile as public Figure 3. Panel (b) plots every level |e|<=6
against Tr C for 24 consecutive fillings; the lines use the physical LF of the fillings, not a fit.
Phase-offset controls and a variance sweep over other chains remain unplotted checks.
"""
# log: verify_w1_physics_fig3_spectral.txt
import math
import time

import numpy as np
from scipy.linalg import eigh_tridiagonal
from scipy.special import digamma, loggamma
from scipy.optimize import brentq

import w1_figcommon as C
from w1_figcommon import BLACK, BLUE, GAMMA, GREY, ORANGE, PURPLE, RED, SKY, plt

t_run = time.time()
ck = C.Checker()
TWO_PI2 = 2 * math.pi ** 2


def cdist(a, b):
    """distance of a - b to the nearest integer"""
    return np.abs(np.mod(a - b + 0.5, 1.0) - 0.5)


def theta_mod(x, NF):
    return x * np.log(NF) - np.imag(loggamma(0.5 + 1j * x))


def offset(d, xmax=2.0):
    """t_0 = Theta(0)/pi mod 1 from the A-hat eigenvalues |x_r| < xmax (circular mean) and the circular spread."""
    x = np.linalg.eigvalsh(d['A'] / d['Om'])
    x = x[np.abs(x) < xmax]
    t = np.mod(-theta_mod(x, d['N'] * d['F']) / np.pi, 1.0)
    t0 = np.mod(np.angle(np.exp(2j * np.pi * t).mean()) / (2 * np.pi), 1.0)
    return t0, np.max(cdist(t, t0))


# ------------------------------------------------------------------------------------------------- (a)
print('== (a) level spacings against the digamma law')
spac = {}
for kind in ('H', 'A', 'B'):
    a, b, mu, n0 = C.chain_cb(1600, kind)
    d = C.tt_setup(a, b, mu, n0)
    e = C.logits(np.linalg.eigvalsh(d['P'][:n0, :n0]))
    NF = d['N'] * d['F']
    em, de = 0.5 * (e[1:] + e[:-1]), np.diff(e)
    w = np.abs(em) <= 16
    pred = TWO_PI2 / (np.log(NF) - np.real(digamma(0.5 + 1j * em[w] / (2 * np.pi))))
    spac[kind] = (em[w], de[w], NF)
    rel = np.max(np.abs(de[w] / pred - 1))
    print(f'  chain {kind}, L=1600: log(LF) = {math.log(NF):.4f}, {w.sum()} spacings in |e| <= 16, max relative deviation from the digamma law {rel:.2e}')
    ck(f'caption, chain {kind}: spacings follow the digamma law to 0.8% for |e| <= 16 (thm:ttphase)', rel < 0.008, f'{rel:.1e}')
    ck(f'negative control, chain {kind}: a constant spacing 2 pi^2/log(LF) (no digamma term) is off by > 5% at |e| ~ 16',
       np.max(np.abs(de[w] / (TWO_PI2 / np.log(NF)) - 1)) > 0.05)

# ------------------------------------------------------------------------------------------------- (b)
print('== (b) lattice offset, 24 consecutive Fermi levels (chain A, cut 0.37 L, L = 800)')
L = 800
Y0 = C.tt_setup(*C.chain_cb(L, 'A', cut=0.37), vectors=False)
ks = np.arange(396, 420)
t0s, trc, dist, ctrl = [], [], [], []
flow = []
levels = []   # (Tr C, entanglement energies with |e| <= 6, LF) for each filling
for k in ks:
    mu = 0.5 * (Y0['E'][k] + Y0['E'][k + 1])
    d = C.tt_setup(*C.chain_cb(L, 'A', mu=mu, cut=0.37))
    t0, _ = offset(d)
    lam=np.linalg.eigvalsh(d['P'][:d['n0'],:d['n0']])[::-1]
    mean=float(np.sum(lam)); q0=int(np.floor(mean))
    central=float(np.log((1-lam[q0])/lam[q0]))
    flow.append((mean-q0,central,d['N']*d['F']))
    ee_ = C.logits(lam)
    levels.append((mean, ee_[np.abs(ee_) <= 6], d['N']*d['F']))
    tc_ = np.trace(d['P'][:d['n0'], :d['n0']])
    t0s.append(t0)
    trc.append(np.mod(tc_ + 0.5, 1.0))
    dist.append(cdist(t0, tc_ + 0.5))
    ctrl.append(cdist(t0, tc_))
t0s, trc, dist, ctrl = map(np.array, (t0s, trc, dist, ctrl))
print('  t_0       =', np.round(t0s, 4))
print('  Tr C + 1/2 =', np.round(trc, 4))
ck('caption: circular offset error < 4.3e-4 for 24 consecutive Fermi levels (thm:ttoffset)', np.max(dist) < 4.3e-4, f'max {np.max(dist):.1e}')
ck('the offset takes at least 12 distinct values mod 1 over the sweep (the sweep is not trivial)', len(np.unique(np.round(trc, 2))) >= 12,
   f'{len(np.unique(np.round(trc, 2)))} distinct values at 0.01')
ck('negative control: Tr C without the 1/2 is off by 1/2 (dist >= 0.49) at every level', np.min(ctrl) > 0.49, f'min {np.min(ctrl):.4f}')
eps = 1e-3
sat = []
for Lsat in (400, 800):
    a = np.concatenate([[eps], np.ones(Lsat - 1), [eps]])
    d = C.tt_setup(a, np.zeros(Lsat + 2), 0.0, Lsat // 2 + 1)
    sat.append(offset(d, xmax=1.5)[1])
ck('negative control: satellite chain of prop:cbtrap, the A-hat eigenvalues do not form the lattice (circular spread > 0.05)', min(sat) > 0.05,
   f'spread {sat[0]:.2f}, {sat[1]:.2f}')

# ------------------------------------------------------------------------------------------------- (c)
print('== (c) variance constant')
pts = []        # (family, L, x = [log F + 1 + gamma]/(2 pi^2), residual V - [log(LF) + 1 + gamma]/(2 pi^2))


def general(kind, mu, cut, Lv):
    a, b, mu_, n0 = C.chain_cb(Lv, kind, mu=mu, cut=cut)
    E, U = eigh_tridiagonal(b, a, select='v', select_range=(-np.inf, mu_))
    lam = np.linalg.eigvalsh(U[:n0].T @ U[:n0])
    F = C.tt_setup(a, b, mu_, n0, vectors=False)['F']
    return (math.log(F) + 1 + GAMMA) / TWO_PI2, C.variance(lam) - (math.log(len(b) * F) + 1 + GAMMA) / TWO_PI2


for kind, mu, cut, Lset in (('H', None, None, (800, 1600)), ('H', 0.9, 0.3, (800, 1600)), ('A', None, None, (800, 1600)), ('A', -0.4, 0.4, (800, 1600)),
                            ('B', None, None, (800, 1600)), ('B', 0.6, 0.5, (800, 1600)), ('R', None, None, (800, 1600)), ('R', 0.0, 0.45, (800, 1600)),
                            ('H', 0.3, 0.12, (800, 1600)), ('A', 0.2, 0.08, (800, 1600))):
    for Lv in Lset:
        pts.append((kind if kind != 'R' else 'B', Lv, *general(kind, mu, cut, Lv)))


fam = np.array([p[0] for p in pts])
LL = np.array([p[1] for p in pts])
xx = np.array([p[2] for p in pts])
rr = np.array([p[3] for p in pts])
LFv = LL * np.exp(TWO_PI2 * xx - 1 - GAMMA)
good = LFv >= 200
big = (LL >= 1600) & (LFv >= 300)
print(f'  {len(pts)} points; x = [log F + 1 + gamma]/(2 pi^2) ranges over [{xx.min():.3f}, {xx.max():.3f}]; {np.sum(~good)} points have L F < 200')
for f_ in ('H', 'A', 'B'):
    m = (fam == f_) & good
    print(f'  {f_}: max|residual| = {np.max(np.abs(rr[m])):.1e} (L F >= 200), at L >= 1600: {np.max(np.abs(rr[m & big])):.1e}')
for p_, x_, r_, lf_ in zip(pts, xx, rr, LFv):
    if lf_ < 200:
        print(f'  excluded (L F = {lf_:.0f} < 200): {p_[0]} L={p_[1]}: residual {r_:+.1e}')
ck('cor:ttvar: |V_L - [log(LF) + 1 + gamma_E]/(2 pi^2)| <= 6e-3 for all chains with L F >= 200, and <= 3e-3 for L >= 1600, L F >= 300',
   np.max(np.abs(rr[good])) < 6e-3 and np.max(np.abs(rr[big])) < 3e-3, f'max {np.max(np.abs(rr[good])):.1e}; L >= 1600: {np.max(np.abs(rr[big])):.1e}')
ck('caption: all 20 variance residuals < 4.8e-3 in magnitude', len(rr) == 20 and np.max(np.abs(rr)) < 4.8e-3)
ck('the constants cover a range >= 0.06 of x (F differs by a factor > 3 between the configurations)', xx[good].max() - xx[good].min() > 0.06,
   f'{xx[good].max() - xx[good].min():.3f}')
ck('negative control: with F -> F/2 the residual is log(2)/(2 pi^2) = 0.0351 above zero for every point with L F >= 200 (rejected, > 0.026)',
   np.min((rr + math.log(2) / TWO_PI2)[good]) > 0.026, f'min {np.min((rr + math.log(2) / TWO_PI2)[good]):.4f}')

# ------------------------------------------------------------------------------------------------- public figure
flow=np.array(flow)
NA_span=float(max(m_ for m_,_,_ in levels)-min(m_ for m_,_,_ in levels))
phase=lambda e,NF:theta_mod(e/(2*np.pi),NF)/np.pi
flow_pred=np.array([brentq(lambda e:phase(e,NF)-(.5-f),-6,6) for f,_,NF in flow])
ck('central level follows the mean-number quantisation law to 0.01',max(abs(flow[:,1]-flow_pred))<.01,
   f'max energy error {max(abs(flow[:,1]-flow_pred)):.2e}')
lat_err=0.0
for m_,ee_,nf in levels:
 for v in ee_:
  r_=phase(v,nf)+m_-.5          # an integer on the predicted lattice
  lat_err=max(lat_err,abs(r_-round(r_)))
ck('every exact level with |e| <= 6 lies on the lattice Theta(e)/pi + Tr C - 1/2 in Z to 1e-3 (phase units), all 24 fillings',lat_err<1e-3,f'max {lat_err:.1e}')
ck('the sweep covers several unit steps of Tr C (several zero crossings)',NA_span>3,f'Tr C spans {NA_span:.2f}')
ck('central levels have both signs and cross near fractional mean 1/2',
   np.any(flow[:,1]>0) and np.any(flow[:,1]<0) and np.all((flow[:,0]-.5)*flow[:,1]<0))
C.style()
plt.rcParams.update({'font.size':9,'axes.labelsize':9,'axes.titlesize':9,
                     'legend.fontsize':8,'xtick.labelsize':8,'ytick.labelsize':8})
fig=plt.figure(figsize=(C.W2,2.9))
gs=fig.add_gridspec(1,2,wspace=.3,left=.075,right=.985,top=.84,bottom=.2)
aS,aF=[fig.add_subplot(gs[j]) for j in range(2)]
ee=np.linspace(-17,17,400); em,de_,NF=spac['A']
aS.plot(ee,TWO_PI2/(np.log(NF)-np.real(digamma(.5+1j*ee/(2*np.pi)))),color=BLUE,label='digamma prediction')
aS.plot(em,de_,'o',mfc='none',mec=BLACK,ms=4,label='exact level spacings')
aS.axhline(TWO_PI2/(np.log(NF)+GAMMA+2*np.log(2)),color=ORANGE,ls='--',lw=.9,label='constant central spacing')
aS.set(xlim=(-17,17),ylim=(1.95,3.25),xlabel=r'entanglement energy $e$ (spacing midpoint)',
       ylabel=r'level spacing $e_{j+1}-e_j$',title='The spectrum is not evenly spaced')
aS.legend(loc='upper center',fontsize=7.5)
C.label(aS,'(a)',x=-.13)
# Unfolded spectral flow: every level with |e| <= 6 against Tr C. Lines: Theta(e)/pi = m + 1/2 - Tr C,
# with LF interpolated linearly in Tr C between the fillings (no fit).
NA=np.array([m_ for m_,_,_ in levels]); NFs=np.array([nf for _,_,nf in levels])
for i, (m_, ee_, _) in enumerate(levels):
 aF.plot(np.full(len(ee_),m_),ee_,'o',mfc='none',mec=BLACK,ms=3.2,zorder=4,label='exact levels' if i==0 else None)
ngrid=np.linspace(NA.min(),NA.max(),400); nfg=np.interp(ngrid,NA,NFs)
for i, m in enumerate(range(int(np.floor(NA.min()))-4,int(np.ceil(NA.max()))+5)):
 ys=np.array([brentq(lambda e:phase(e,nf)-(m+.5-n_),-60,60) for n_,nf in zip(ngrid,nfg)])
 aF.plot(ngrid,ys,color=BLUE,lw=.9,zorder=3,label='quantisation law' if i==0 else None)
for h in np.arange(np.ceil(NA.min()-.5), np.floor(NA.max()-.5)+1)+.5:
 aF.axvline(h,color=GREY,lw=.5,ls=':')
aF.axhline(0,color=GREY,lw=.6)
aF.set(xlim=(NA.min()-.2,NA.max()+.2),ylim=(-6.35,6.35),xlabel=r'mean block particle number $\langle N_A\rangle$',
       ylabel=r'entanglement energy $e$',title='Filling drives the levels through zero')
C.label(aF,'(b)',x=-.13)
C.save(fig,'w1_spectral_structure.pdf')
print(f'runtime {time.time()-t_run:.1f} s')
ck.finish('digamma spacing and central-level flow illustrated; offset and variance regressions unplotted')
