#!/usr/bin/env python3
"""Verifier for thm:higherfar-turn of notes/far_weight_higher.tex: the higher far weights ||B~ A^k|| at turning ends.

Chains are those of verify_w1_calibration_turning.py (class Chain: P, a, b, g, n0, turning points zl, zr); hoT is the band-top turn.
ho, ntrap: two turning ends; halfL: left (block-side) turning end, right Dirichlet end; half: its mirror (block-side Dirichlet end,
far-side turning end); gen: two Dirichlet ends with A'(0), B'(0) != 0 (control for k = 4). A^ is the block operator of def:tt on 1..n0,
B~ = P[n0+1.., 1..n0]; rho_n = min(d_n^{-1/2}, L^{1/3}), d_n the distance to the nearest turning point.
  [1] ||B~ A^k||, k = 1..4, and ||B~ A^k||_HS^2 / log L, k = 2, 3: flat in L = 400..3200 (k = 4 only on chains with a block-side turning end).
  [2] the entrywise bound (n'-n) |(B~ A^k)(n',n)| / sqrt(rho_n' rho_n), k = 2, 3: bounded.
  [3] deep forbidden columns: max |F_i(H)(n',p)|, p <= L(zl - 0.05), n' > n0, i <= 3, is exponentially small; freezing g on t < zl - 0.06
      (the far zone of def:tt) changes ||B~ A^k|| (k <= 3) by < 1e-6.
  [4] negative controls: on gen ||B~ A^4|| grows (the node defect, rem:k4(1)); without the weight rho the entry ratio of [2] grows near the turns.
  [5] the junction: a relative O(1/L) jump of Delta tau at a site n_j between the turn and the cut makes ||B~ A^3|| grow (k = 2 flat);
      the same junction beyond the cut is harmless (the k = 3 junction condition of the theorem is needed).
  [6] a kink of B with the chain's own profile: ||B~ A^3|| flat (what matters is the consistency of g with the chain, not Delta^3 g alone).
Floating-point evidence only.
"""
import os as _os_pin
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    _os_pin.environ[_v] = "1"  # BLAS thread count changes rounding-level output
def _fl(x, floor=1e-12):
    """Rounding-level residuals print as a bound, not as noise."""
    return f"<{floor:.0e}" if abs(x) < floor else f"{x:.1e}"
import os
import sys
import math
import numpy as np
from scipy.linalg import eigh_tridiagonal

HERE = os.path.dirname(os.path.abspath(__file__))
_src = open(os.path.join(HERE, 'verify_w1_calibration_turning.py')).read()
exec(_src[:_src.index('\nLS = [')])
PROFS['hoT'] = (lambda t: np.ones_like(t), lambda t: -4 * (2 * t - 1) ** 2, 0.0, 0.42)
LS = [400, 800, 1600, 3200]
FAIL = []


def ok(cond, msg):
    print(('  PASS ' if cond else '  FAIL ') + msg)
    if not cond: FAIL.append(msg)


def rho_vector(ch):
    t = np.arange(1, ch.N + 1) / ch.L
    turns = [z for z, f in ((ch.zl, ch.left_turn), (ch.zr, ch.right_turn)) if f]
    if not turns: return np.ones(ch.N)
    d = np.min(np.abs(t[:, None] - np.array(turns)[None, :]), axis=1)
    return np.minimum(np.maximum(d, 1e-12) ** -0.5, ch.L ** (1 / 3))


def far_weights(ch, g=None, kmax=4):
    g = ch.g if g is None else g
    n0 = ch.n0
    Om = 2 * math.sin(ch.phi) * (g[n0 - 1] + g[n0]) * ch.af[n0 - 1]
    ns = np.arange(1, n0 + 1)
    A = np.diag(2 * g[ns] * (ch.b[:n0] - ch.muF) / Om)
    off = (g[ns[:-1]] + g[ns[1:]]) * ch.a[:n0 - 1] / Om
    A += np.diag(off, 1) + np.diag(off, -1)
    rho = rho_vector(ch)
    dist = np.arange(n0 + 1, ch.N + 1)[:, None] - ns[None, :]
    wgt = np.sqrt(rho[n0:][:, None] * rho[:n0][None, :])
    M, out = ch.P[n0:, :n0].copy(), {}
    for k in range(1, kmax + 1):
        M = M @ A
        out[k] = (np.linalg.norm(M, 2), np.sum(M ** 2) / math.log(ch.L), np.max(np.abs(M) * dist / wgt), np.max(np.abs(M) * dist))
    return out


def forbidden_kernel(ch):
    nfz = int(math.floor(ch.L * (ch.zl - 0.05)))
    ev, V = eigh_tridiagonal(ch.b, ch.a)
    occ = ev <= ch.muF
    return max(float(np.max(np.abs(((V[:, occ] * ((ev[occ] - ch.muF) ** i)[None, :]) @ V[:, occ].T)[ch.n0:, :nfz - 3]))) for i in range(4))


res = {}
print('[1]-[2] far weights, L =', LS)
for prof in ('ho', 'ntrap', 'halfL', 'half', 'hoT', 'gen'):
    rows = [far_weights(Chain(L, prof)) for L in LS]
    res[prof] = rows
    print(f'{prof:5s}' + ''.join(f'  ||BA^{k}|| ' + ' '.join(f'{r[k][0]:.4f}' for r in rows) for k in (1, 2, 3, 4)))
    print('      HS^2/log L (k=2,3): ' + ' '.join(f'{r[2][1]:.5f}/{r[3][1]:.5f}' for r in rows)
          + '   entry ratio (k=2,3): ' + ' '.join(f'{r[2][2]:.3f}/{r[3][2]:.3f}' for r in rows))
flat = lambda v: max(v) / min(v)
for prof in ('ho', 'ntrap', 'halfL', 'half', 'hoT'):
    r = res[prof]
    ks = (2, 3, 4) if prof != 'half' else (2, 3)
    f = max(flat([x[k][0] for x in r]) for k in ks)
    fh = max(flat([x[k][1] for x in r]) for k in (2, 3))
    ok(f < 1.15 and fh < 1.15, f'{prof}: [1] norms flat (max/min over L {f:.2f}, HS^2/log L {fh:.2f}; k = {ks})')
    ok(max(x[k][2] for x in r for k in (2, 3)) < 1.0, f'{prof}: [2] entrywise rho-weighted ratio bounded ({max(x[k][2] for x in r for k in (2, 3)):.3f})')

print('[3] deep forbidden columns and far-zone freezing')
for prof in ('ho', 'ntrap', 'halfL', 'hoT'):
    fz = [forbidden_kernel(Chain(L, prof)) for L in (400, 800, 1600)]
    ok(fz[-1] < 1e-12 and fz[-1] < fz[0], f'{prof}: [3] max |F_i(H)(n\',p)| on deep forbidden columns ' + ' '.join(_fl(v) for v in fz))
for L in (400, 800, 1600):
    ch = Chain(L, 'ntrap'); g = ch.g.copy(); nm = max(1, int(math.ceil(L * (ch.zl - 0.06)))); g[:nm] = g[nm]
    a, b = far_weights(ch, kmax=3), far_weights(ch, g=g, kmax=3)
    d = max(abs(a[k][0] - b[k][0]) for k in (1, 2, 3))
    ok(d < 1e-6, f'ntrap L={L}: [3] freezing g in the far zone changes ||B~ A^k|| by {_fl(d)}')

print('[4] negative controls')
g4 = [x[4][0] for x in res['gen']]
ok(g4[-1] > 1.8 * g4[0], f'gen: [4] ||B~ A^4|| grows at a Dirichlet end with A\'(0), B\'(0) != 0: ' + ' '.join(f'{v:.4f}' for v in g4))
for prof in ('ho', 'ntrap'):
    u = [x[3][3] for x in res[prof]]
    ok(u[-1] > 1.3 * u[0], f'{prof}: [4] without the weight rho the entry ratio (n\'-n)|(B~ A^3)(n\',n)| grows: ' + ' '.join(f'{v:.3f}' for v in u))
print('[5] the layer junction: a relative O(1/L) jump of the increments of tau at n_j (as at a junction n_- of lem:trapprofile)')


def g_junction(ch, nj, delta):
    n = np.arange(ch.N + 2); t = n / ch.N
    G = np.where(t < ch.zl, ch.Gn, np.cos(np.pi * (ch.tau(t) + delta * np.maximum(n - nj, 0) / ch.N ** 2)))
    return G - 0.5 * (G[ch.n0] + G[ch.n0 + 1])


for prof in ('ntrap', 'ho'):
    for side, off in (('block', -0.1), ('far', 0.1)):
        w = [far_weights(ch, g=g_junction(ch, int(ch.n0 + off * L), 4.0), kmax=3) for L in LS for ch in [Chain(L, prof)]]
        k2, k3 = [x[2][0] for x in w], [x[3][0] for x in w]
        print(f'{prof:5s} junction on the {side:5s} side (delta = 4): ||B~A^2|| ' + ' '.join(f'{v:.4f}' for v in k2) + '   ||B~A^3|| ' + ' '.join(f'{v:.4f}' for v in k3))
        ok(flat(k2) < 1.15, f'{prof}, {side} side: [5] k = 2 unaffected by the junction')
        if side == 'block':
            ok(k3[-1] > 3 * k3[0], f'{prof}, block side: [5] k = 3 grows with a junction between the turn and the cut ({k3[0]:.3f} -> {k3[-1]:.3f})')
        else:
            ok(flat(k3) < 1.15, f'{prof}, far side: [5] k = 3 unaffected by a junction beyond the cut')
print('[6] a kink of B in the block at t = 0.44 (cut 0.45), profile the chain\'s own travel time')
A_, B_, mu_, cut_ = PROFS['ntrap']
PROFS['ntrapK'] = (A_, lambda t: B_(t) + 0.3 * np.abs(t - 0.44), mu_, cut_)
kk = [far_weights(Chain(L, 'ntrapK'), kmax=3)[3][0] for L in LS]
ok(flat(kk) < 1.15, 'ntrapK: [6] ||B~ A^3|| stays flat: ' + ' '.join(f'{v:.4f}' for v in kk))
print('all checks passed' if not FAIL else f'{len(FAIL)} FAILED')
sys.exit(1 if FAIL else 0)
