"""W1: accuracy of the one-orbit predictions at the cloud sizes of quantum-gas microscopes.

Numerical illustration (exact lattice values against the asymptotic formulas, no fitted parameters) for the lattice
harmonic trap of Fig. fig:picture (a_n = 1, b_n = 4 (2n/N - 1)^2, levels filled to mu = 0, midgap Fermi level), with
N from 24 to 384 sites (about 6 to 100 fermions) and cuts at x0 = 0.3, 0.38 and 0.5 (0.38 is the cut of Fig. fig:picture; the centre cut is unusually accurate by symmetry).
Compared with the exact restricted correlation matrix:
  * number variance  V = [log(LF) + 1 + gamma_E] / (2 pi^2)                     (eq:mainvar, res:constants)
  * von Neumann entropy S = log(LF)/6 + E_1                                      (eq:mainentropy, n = 1)
  * entanglement energies with |e| <= 2 pi from the quantisation law            (eq:introlattice, res:lattice)
    N(e_j) = j - 1/2 - <N_A>,  N(e) = [e log(LF)/(2 pi) - arg Gamma(1/2 + i e/(2 pi))] / pi.
log(LF) is Orbit.Lambda of w1_figcommon (eq:mainF with the continuum orbit travel time), as in Fig. fig:picture(d).
E_1 = (1/pi) int H_1(1/(1+e^{2 pi s})) [-Re psi(1/2 + i s)] ds (a research note, proof of thm:entropy) is cross-checked
against Jin--Korepin's Upsilon_1/2 = 0.2475 (two ends: 0.4950179).
The table rows are quoted in the paper's discussion (Sec. sec:discussion, Experiments).
"""
import math
import time

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.special import digamma, loggamma

import w1_figcommon as C

t0 = time.time()
ck = C.Checker()
V0, MU0 = 4.0, 0.0
SIZES = (24, 48, 96, 192, 384)
CUTS = (0.3, 0.38, 0.5)
TWO_PI2 = 2 * math.pi ** 2


def H1(t):
    return 0.0 if t <= 0 or t >= 1 else -t * math.log(t) - (1 - t) * math.log(1 - t)


def occ(e):
    return 0.5 * (1 - math.tanh(e / 2))


E1 = quad(lambda s: H1(occ(2 * math.pi * s)) * (-digamma(0.5 + 1j * s).real) / math.pi, -12, 12,
          epsabs=1e-13, limit=400)[0]
ck('E_1 equals half of the Jin-Korepin constant 0.4950179 (to 1e-6)', abs(E1 - 0.4950179 / 2) < 1e-6, f'E_1 = {E1:.7f}')


def counting(e, ell):
    return (e * ell / (2 * math.pi) - loggamma(0.5 + 1j * e / (2 * math.pi)).imag) / math.pi


rows = []
print(f'{"N":>4} {"x0":>5} {"fermions":>8} {"LF":>7} {"V exact":>8} {"V pred":>8} {"dV/V":>7} '
      f'{"S exact":>8} {"S pred":>8} {"dS/S":>7} {"#lev":>4} {"max de":>7}')
for N in SIZES:
    U, k, muF = C.trap_data(N, V0, MU0)
    orb = C.trap_orbit(muF, V0)
    for x in CUTS:
        n0 = int(round(x * N))
        lam = np.clip(np.linalg.eigvalsh(U[:n0] @ U[:n0].T), 0.0, 1.0)
        V = float(np.sum(lam * (1 - lam)))
        S = float(sum(H1(t) for t in lam))
        ell = orb.Lambda((n0 + 0.5) / N, N)
        Vp, Sp = (ell + 1 + C.GAMMA) / TWO_PI2, ell / 6 + E1
        NA = float(np.sum(lam))
        e = np.sort(np.log((1 - lam[(lam > 1e-14) & (lam < 1 - 1e-14)]) / lam[(lam > 1e-14) & (lam < 1 - 1e-14)]))
        nneg = int(np.sum(lam >= 1 - 1e-14))          # numerically full modes come first in the j ordering
        errs = []
        for i, ej in enumerate(e):
            if abs(ej) > 2 * math.pi:
                continue
            target = nneg + i + 1 - 0.5 - NA
            ep = brentq(lambda y: counting(y, ell) - target, -40, 40)
            errs.append(abs(ep - ej))
        de = max(errs) if errs else float('nan')
        rows.append(dict(N=N, x=x, k=k, LF=math.exp(ell), dV=(V - Vp) / V, dS=(S - Sp) / S, de=de, nl=len(errs)))
        print(f'{N:4d} {(n0 + .5) / N:5.3f} {k:8d} {math.exp(ell):7.1f} {V:8.4f} {Vp:8.4f} {(V - Vp) / V:+7.3f} '
              f'{S:8.4f} {Sp:8.4f} {(S - Sp) / S:+7.3f} {len(errs):4d} {de:7.3f}')

big = [r for r in rows if r['k'] >= 25]
ck('with at least 25 fermions the variance is within 3% and the entropy within 1% of the orbit prediction',
   all(abs(r['dV']) < 0.03 and abs(r['dS']) < 0.01 for r in big),
   f'max |dV/V| = {max(abs(r["dV"]) for r in big):.3f}, max |dS/S| = {max(abs(r["dS"]) for r in big):.3f}')
small = [r for r in rows if r['k'] < 25]
ck('with 6 or 13 fermions the cut nearest the edge (x0 = 0.3) is off by more than 5% in the variance (size of the finite-N regime)',
   all(abs(r['dV']) > 0.05 for r in small if r['x'] == 0.3),
   f'{[round(r["dV"], 3) for r in small if r["x"] == 0.3]}')
ck('every level with |e| <= 2 pi, at every size and cut, is within 0.15 of the quantisation law',
   all(r['de'] < 0.15 for r in rows), f'max error {max(r["de"] for r in rows):.3f}')
ck('the largest cloud (N = 384, 104 fermions) is within 0.2% for the variance and the entropy',
   all(abs(r['dV']) < 0.002 and abs(r['dS']) < 0.002 for r in rows if r['N'] == 384))
print(f'runtime {time.time() - t0:.1f} s')
ck.finish('numerical illustration of practical accuracy; exact lattice values against the asymptotic formulas')
