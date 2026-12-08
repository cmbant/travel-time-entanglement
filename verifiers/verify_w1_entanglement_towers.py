#!/usr/bin/env python3
"""Regressions for charge towers and the large-index phase-lattice limit.

These test finite fermion counting and the exact Gamma-phase model, not the
microscopic estimates that compare a chain to the model.
"""
from collections import Counter
from itertools import combinations
import numpy as np
from scipy.optimize import brentq
from scipy.special import loggamma, zeta


def partitions(m):
    p = [1] + [0] * m
    for k in range(1, m + 1):
        for j in range(k, m + 1):
            p[j] += p[j - k]
    return p


# Occupied indices -M,...,q (relative to a filled reference); partitions
# of the excess sum give exactly p(m) once there is room at each end.
M, mmax = 7, 5
sites = range(1 - M, M + 1)
p = partitions(mmax)
for q in range(-2, 3):
    size = M + q
    base = sum(range(1 - M, q + 1))
    counts = Counter(sum(c) - base for c in combinations(sites, size))
    assert [counts[m] for m in range(mmax + 1)] == p
print('PASS: exact charge-sector partition multiplicities, including edge of tested window')

# The charge sum/oscillator product and the particle-hole product agree
# uniformly across a half-integer crossing and for a range of scaled indices.
k = np.arange(-200, 201, dtype=float)
r = np.arange(1, 201, dtype=float)
for mu in (0., .13, .499999, .5, .500001, .87, 1.):
    d = abs(mu - np.rint(mu))
    u = mu + .5
    for a in (.6, 1., 2., 5.):
        ph = np.logaddexp(0., -a * np.abs(k - u)).sum()
        charge = a*d*d/2 + np.log(np.exp(-a*(k-mu)**2/2).sum())
        oscillator = -np.log1p(-np.exp(-a*r)).sum()
        assert abs(ph-charge-oscillator) < 2e-13
        B2 = (u % 1)**2 - (u % 1) + 1/6
        assert abs(B2 - (d*d - 1/12)) < 2e-15
print('PASS: charge/oscillator product, Bernoulli cancellation and half-integer offsets')

# The exact phase inverse, compared with the linear central ladder.
# The log partition error is O(ellprime^-3) for n*Delta fixed.
psi_half = -np.euler_gamma - 2*np.log(2.)
cubic = 14*np.pi**4*zeta(3)/3
for ell in (30., 60., 120., 240.):
    ellprime = ell - psi_half
    Delta = 2*np.pi**2/ellprime
    for mu in (.0, .27, .5, .81):
        ts = np.arange(-45, 46) - mu - .5
        def phase(e):
            s = e/(2*np.pi)
            return (s*ell - loggamma(.5+1j*s).imag)/np.pi
        es = np.array([brentq(lambda e: phase(e)-t, -100., 100., xtol=5e-14) for t in ts])
        assert np.max(np.abs(es[abs(ts) <= 4]-Delta*ts[abs(ts) <= 4]))*ellprime**4 < 70000
        central = abs(ts) <= 4
        assert np.max(np.abs(es[central]-Delta*ts[central]-cubic*ts[central]**3/ellprime**4))*ellprime**6 < 2e7
        for a in (.6, 1., 2., 5.):
            n = a/Delta
            err = abs(np.logaddexp(0., -n*abs(es)).sum() - np.logaddexp(0., -a*abs(ts)).sum())
            assert err*ellprime**3 < 2000
print('PASS: central phase inversion, cubic splitting and large-index log partition error at four scales')

# Simultaneous matched-frame estimate, allowing repeated exterior eigenvalues.
rng = np.random.default_rng(20261124)
for N in (12, 48, 128):
    q = N//2
    j = np.arange(N//4, N//4+q)
    vals = np.r_[np.zeros(N//4), np.linspace(.1, .9, q), np.ones(N-N//4-q)]
    V = np.eye(N)[:, j]
    U, _ = np.linalg.qr(V + 1e-5*rng.normal(size=V.shape))
    U *= np.sign(U[j, np.arange(q)])
    diag = np.sum(U*vals[:, None]*U, axis=0)
    R = vals[:, None]*U - U*diag
    diff = vals[:, None]-diag
    mask = np.ones_like(diff, dtype=bool)
    mask[j, np.arange(q)] = False
    K = np.zeros_like(diff)
    K[mask] = 1/diff[mask]
    eta = np.linalg.norm(K, axis=1).max()*np.linalg.norm(R, 2)
    assert eta < .1
    assert np.linalg.norm(U-V, 2) <= eta+eta**2+1e-13
print('PASS: simultaneous rectangular spectral frames with repeated exterior eigenvalues')
print('All four tower/crossover/frame regressions passed.')
