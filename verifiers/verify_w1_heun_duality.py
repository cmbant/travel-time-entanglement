"""Duality lemma and Heun commutant of the folded Racah chain (W1 paper, lem:duality, thm:heun, eq:fold, eq:model).

The proofs are analytic (spin-L rotation algebra).  This script checks them in floating point for L = 4, 6, 10, 16:
  - on the folded sector S, X = K_z^2 and Y = K_x^2 have the matrices of eq:model;
  - V = exp(-i pi K_y / 2) maps S to itself; its matrix U is the fold formula eq:fold exactly (no column signs),
    and U = U^T = U^-1;
  - U^T Y U = diag(r^2) and U^T X U = Y (X is the Jacobi matrix Y in the eigenbasis of Y);
  - for every pair of even cuts Q, R < L: [H, W] = [H, P] = 0, and the links of H vanish exactly at the cut (X basis)
    and at the Fermi link (Y basis), and nowhere else.
Negative control: a midgap shifted by 1 leaves a nonzero commutator.
"""
import time
import numpy as np
from scipy.linalg import expm

t0 = time.time()
fails = 0


def check(name, ok, info=''):
    global fails
    fails += not ok
    print(('PASS ' if ok else 'FAIL ') + name + (' : ' + info if info else ''))


for L in (4, 6, 10, 16):
    m = np.arange(L, -L - 1, -1)
    d = len(m)
    Kz = np.diag(m).astype(float)
    Kp = np.zeros((d, d))
    for i in range(1, d):
        Kp[i - 1, i] = np.sqrt((L - m[i]) * (L + m[i] + 1))
    Km = Kp.T
    Kx, Ky = (Kp + Km) / 2, (Kp - Km) / 2j
    V = expm(-1j * np.pi / 2 * Ky)
    check(f'L={L}: V is real', np.abs(V.imag).max() < 1e-10)
    V = V.real
    idx = {mm: i for i, mm in enumerate(m)}
    qs = list(range(0, L + 1, 2))
    n = len(qs)
    E = np.zeros((d, n))
    for k, q in enumerate(qs):
        if q == 0:
            E[idx[0], k] = 1
        else:
            E[idx[q], k] = E[idx[-q], k] = 1 / np.sqrt(2)
    Pi = E @ E.T
    X, Y, U = E.T @ Kz @ Kz @ E, E.T @ Kx @ Kx @ E, E.T @ V @ E
    yo = lambda q: 0.25 * np.sqrt((L - q) * (L - q - 1) * (L + q + 1) * (L + q + 2))
    Ymodel = np.diag([0.5 * (L * (L + 1) - q * q) for q in qs])
    for k, q in enumerate(qs[:-1]):
        Ymodel[k, k + 1] = Ymodel[k + 1, k] = (np.sqrt(2) if q == 0 else 1) * yo(q)
    Ufold = np.array([[np.sqrt((2 - (q == 0)) * (2 - (r == 0))) * V[idx[q], idx[r]] for r in qs] for q in qs])
    check(f'L={L}: X = diag(q^2), Y = eq:model on S', np.allclose(X, np.diag(np.array(qs) ** 2.)) and np.allclose(Y, Ymodel))
    check(f'L={L}: V maps S to S', np.abs((np.eye(d) - Pi) @ V @ E).max() < 1e-10)
    check(f'L={L}: U equals eq:fold exactly, U = U^T = U^-1',
          np.allclose(U, Ufold) and np.allclose(U, U.T) and np.allclose(U @ U, np.eye(n)))
    check(f'L={L}: U^T Y U = diag(r^2), U^T X U = Y',
          np.allclose(U.T @ Y @ U, np.diag(np.array(qs) ** 2.)) and np.allclose(U.T @ X @ U, Y))
    worst, links_ok = 0.0, True
    I = np.eye(n)
    for Q in qs[:-1]:
        for R in qs[:-1]:
            muQ, muR = Q * Q + 2 * Q + 2, R * R + 2 * R + 2
            H = (X - muQ * I) @ (Y - muR * I)
            H = H + H.T
            W = np.diag([1. if q <= Q else 0. for q in qs])
            P = U @ np.diag([1. if r <= R else 0. for r in qs]) @ U.T
            scale = np.abs(H).max()
            worst = max(worst, np.abs(H @ W - W @ H).max() / scale, np.abs(H @ P - P @ H).max() / scale)
            for M, k in ((H, qs.index(Q)), (U.T @ H @ U, qs.index(R))):
                off = np.abs(np.diag(M, 1)) / scale
                links_ok &= off[k] < 1e-10 and np.all(np.delete(off, k) > 1e-10)
                links_ok &= np.abs(M - np.triu(np.tril(M, 1), -1)).max() / scale < 1e-10
    tolerance = 1e-12
    residual = f'<{tolerance:.0e}' if worst < tolerance else f'{worst:.1e}'
    check(f'L={L}: [H,W] = [H,P] = 0 for all cuts (relative)', worst < tolerance, f'max {residual}')
    check(f'L={L}: H tridiagonal in both bases, links vanish exactly at the cut / Fermi link', links_ok)
    Q, R = qs[len(qs) // 2 - 1], qs[len(qs) // 2 - 1]
    H = (X - (Q * Q + 2 * Q + 3) * I) @ (Y - (R * R + 2 * R + 2) * I)
    H = H + H.T
    W = np.diag([1. if q <= Q else 0. for q in qs])
    c = np.abs(H @ W - W @ H).max() / np.abs(H).max()
    check(f'L={L}: NEG midgap mu_Q + 1 breaks [H,W] = 0', c > 1e-3, f'{c:.2e}')

print(f'runtime {time.time() - t0:.1f} s')
print('ALL PASS' if fails == 0 else f'{fails} FAILED')
raise SystemExit(fails != 0)
