#!/usr/bin/env python3
"""Finite checks for the folded squared-spin Racah/free-fermion benchmark.

The construction uses an integer-spin representation, restricts K_x^2 and K_z^2
to one fixed m-parity and reflection-even sector, and checks the exact finite
projector/Heun statements used by the research note.

Requires: numpy
"""

# log: finite_checks.txt

from __future__ import annotations
import argparse
import math
import numpy as np


def spin_operators(L: int):
    if L < 4 or L % 2:
        raise ValueError("Use an even integer spin L >= 4 for this checker.")
    m = np.arange(-L, L + 1, dtype=float)
    jp = np.zeros((m.size, m.size), dtype=float)
    for i, mi in enumerate(m[:-1]):
        jp[i + 1, i] = math.sqrt(L * (L + 1) - mi * (mi + 1))
    jx = (jp + jp.T) / 2.0
    jz = np.diag(m)
    return m, jx, jz


def folded_even_sector(L: int):
    """Return q-grid and X=Kz^2, Y=Kx^2 in m-even/reflection-even sector."""
    m, jx, jz = spin_operators(L)
    qs = np.arange(0, L + 1, 2, dtype=int)
    V = np.zeros((m.size, qs.size), dtype=float)
    for col, q in enumerate(qs):
        if q == 0:
            V[np.where(m == 0)[0][0], col] = 1.0
        else:
            ip = np.where(m == q)[0][0]
            im = np.where(m == -q)[0][0]
            V[ip, col] = 1.0 / math.sqrt(2.0)
            V[im, col] = 1.0 / math.sqrt(2.0)
    X = V.T @ (jz @ jz) @ V
    Y = V.T @ (jx @ jx) @ V
    return qs, X, Y


def spectral_projector(A: np.ndarray, cutoff: float):
    w, U = np.linalg.eigh(A)
    mask = w <= cutoff + 1e-9
    return U[:, mask] @ U[:, mask].T


def rel_commutator(A: np.ndarray, B: np.ndarray):
    C = A @ B - B @ A
    denom = max(1.0, np.linalg.norm(A, "fro") * np.linalg.norm(B, "fro"))
    return np.linalg.norm(C, "fro") / denom


def entropy(eigs: np.ndarray):
    z = np.clip(eigs, 1e-15, 1 - 1e-15)
    return float(np.sum(-z * np.log(z) - (1 - z) * np.log(1 - z)))


def run(L: int, Q: int, R: int):
    qs, X, Y = folded_even_sector(L)
    if Q not in qs or R not in qs or Q >= L or R >= L:
        raise ValueError(f"Q,R must lie on {list(qs[:-1])}")
    PX = spectral_projector(X, float(Q * Q))
    PY = spectral_projector(Y, float(R * R))
    Cfull = PX @ PY @ PX

    muQ = 0.5 * (Q * Q + (Q + 2) * (Q + 2))
    muR = 0.5 * (R * R + (R + 2) * (R + 2))
    I = np.eye(X.shape[0])
    Heun = (X - muQ * I) @ (Y - muR * I) + (Y - muR * I) @ (X - muQ * I)

    ix = np.where(np.diag(PX) > 0.5)[0]
    C = Cfull[np.ix_(ix, ix)]
    occ = np.linalg.eigvalsh(C)

    # Exact nonzero-spectrum duality: P_X P_Y P_X and P_Y P_X P_Y.
    Dfull = PY @ PX @ PY
    a = np.linalg.eigvalsh(Cfull)
    b = np.linalg.eigvalsh(Dfull)
    a = a[a > 1e-10]
    b = b[b > 1e-10]
    dual_res = np.max(np.abs(a - b)) if a.size else 0.0

    # The folded Leonard pair has the same quadratic spectrum in both directions.
    xspec = np.linalg.eigvalsh(X)
    yspec = np.linalg.eigvalsh(Y)
    grid_res = np.max(np.abs(xspec - yspec))

    # Y must be Jacobi/tridiagonal in the ordered X basis.
    tri = np.triu(np.tril(Y, 1), -1)
    tridiag_res = np.max(np.abs(Y - tri))

    print("FreeFermionRacah finite verification")
    print(f"L={L} Q={Q} R={R} sector_dim={len(qs)} subsystem_rank={len(ix)}")
    print(f"quadratic_grid_max_abs={grid_res:.3e}")
    print(f"Y_tridiagonal_max_abs={tridiag_res:.3e}")
    print(f"projector_idempotence_X={np.linalg.norm(PX@PX-PX, 'fro'):.3e}")
    print(f"projector_idempotence_Y={np.linalg.norm(PY@PY-PY, 'fro'):.3e}")
    print(f"heun_comm_PX_rel={rel_commutator(Heun, PX):.3e}")
    print(f"heun_comm_PY_rel={rel_commutator(Heun, PY):.3e}")
    print(f"heun_comm_C_rel={rel_commutator(Heun, Cfull):.3e}")
    print(f"dual_nonzero_spectrum_max_abs={dual_res:.3e}")
    print(f"occupation_min={occ.min():.16e}")
    print(f"occupation_max={occ.max():.16e}")
    print(f"entropy_vn={entropy(occ):.12f}")
    ok = (
        grid_res < 1e-10
        and tridiag_res < 1e-12
        and rel_commutator(Heun, PX) < 1e-12
        and rel_commutator(Heun, PY) < 1e-12
        and rel_commutator(Heun, Cfull) < 1e-12
        and dual_res < 1e-10
        and occ.min() > -1e-10
        and occ.max() < 1 + 1e-10
    )
    print("RESULT=" + ("PASS" if ok else "FAIL"))
    return 0 if ok else 1


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--L", type=int, default=40)
    p.add_argument("--Q", type=int, default=14)
    p.add_argument("--R", type=int, default=20)
    a = p.parse_args()
    raise SystemExit(run(a.L, a.Q, a.R))
