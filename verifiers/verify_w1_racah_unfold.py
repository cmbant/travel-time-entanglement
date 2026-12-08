"""Lemma lem:unfold and Remark rem:racahunfold (W1 notes/racah_chain.tex; formerly paper a research note).

The folded Racah chain is the reflection-even sector of the smooth chain Y_u on q in {-L,...,L} (even q).
Checks: (i) the even sector of Y_u is the folded chain and P(q,q') = P_u(q,q') + P_u(q,-q') exactly;
(iii) ||chi_N (P - P_arc) chi_N|| <= C N^2 / L with the angle of eq:fermiangle, and the reflected block is O(N/L);
remark: S(C_L) = S(C_[-Q,Q]) - S(C_-) exactly, and S(C_L) - S(C_-) small (equal scales).
"""
import os as _os_pin
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    _os_pin.environ[_v] = "1"  # BLAS thread count changes rounding-level output
def _fl(x, floor=1e-12):
    """Rounding-level residuals print as a bound, not as noise."""
    return f"<{floor:.0e}" if abs(x) < floor else f"{x:.1e}"
import numpy as np
from numpy.linalg import eigh, eigvalsh

FAIL = []
def check(ok, msg):
    print(("  PASS  " if ok else "  FAIL  ") + msg)
    if not ok:
        FAIL.append(msg)

def chain(L, mode):
    yo = lambda q: 0.25 * np.sqrt((L - q) * (L - q - 1) * (L + q + 1) * (L + q + 2))
    qs = {'un': np.arange(-L, L + 1, 2), 'fold': np.arange(0, L + 1, 2), 'odd': np.arange(2, L + 1, 2)}[mode]
    Y = np.diag(0.5 * (L * (L + 1) - qs.astype(float) ** 2))
    for i in range(len(qs) - 1):
        q = qs[i]
        v = yo(q) if q >= 0 else yo(-q - 2)
        if mode == 'fold' and q == 0:
            v *= np.sqrt(2)
        Y[i, i + 1] = Y[i + 1, i] = v
    return qs, Y

def proj(Y, mu):
    E, U = eigh(Y)
    return U[:, E < mu] @ U[:, E < mu].T

def arc(phi, M):
    n = np.arange(M + 1); d = n[:, None] - n[None, :]
    dd = np.where(d == 0, 1, d)
    return np.where(d == 0, 1 - phi / np.pi, -np.sin(phi * dd) / (np.pi * dd))

def H1(C):
    l = np.clip(eigvalsh(C), 1e-15, 1 - 1e-15)
    return -np.sum(l * np.log(l) + (1 - l) * np.log(1 - l))

print("[1] parity split and the reflection identity")
ratios = {}
for L in (400, 800, 1600):
    R = int(0.5 * L) // 2 * 2; Q = int(0.3 * L) // 2 * 2; mu = R * R + 2 * R + 2
    qf, Yf = chain(L, 'fold'); qu, Yu = chain(L, 'un'); qo, Yo = chain(L, 'odd')
    # even sector basis
    n = len(qu); E = np.zeros((n, len(qf)))
    for j, q in enumerate(qf):
        if q == 0: E[list(qu).index(0), j] = 1
        else: E[list(qu).index(q), j] = E[list(qu).index(-q), j] = 1 / np.sqrt(2)
    err_sector = np.abs(E.T @ Yu @ E - Yf).max() / np.abs(Yf).max()
    P, Pu = proj(Yf, mu), proj(Yu, mu)
    i = {q: k for k, q in enumerate(qu)}
    D = max(abs(P[a, b] - Pu[i[qa], i[qb]] - Pu[i[qa], i[-qb]]) for a, qa in enumerate(qf) for b, qb in enumerate(qf) if qa >= 2 and qb >= 2 and (a + b) % 7 == 0)
    check(err_sector < 1e-14 and D < 1e-12, f"L={L}: even sector of Y_u = folded chain (rel {_fl(err_sector)}); P = P_u + reflected (max {_fl(D)})")
    al, be = Q / L, R / L; phi = 2 * np.arccos(be / np.sqrt(1 - al ** 2))
    iQ = list(qf).index(Q)
    for M in (8, 32):
        idx = [iQ - k for k in range(M + 1)]
        e = np.linalg.norm(P[np.ix_(idx, idx)] - arc(phi, M), 2)
        refl = np.linalg.norm(Pu[np.ix_([i[Q - 2 * k] for k in range(M + 1)], [i[-(Q - 2 * k)] for k in range(M + 1)])], 2)
        ratios[(L, M)] = (e * L / M ** 2, refl * L / M)
        print(f"    L={L} N={M}: ||chi(P-Parc)chi|| L/N^2 = {e * L / M ** 2:.3f}   ||reflected|| L/N = {refl * L / M:.3f}")
    A = np.abs(qu) <= Q
    Su = H1(Pu[np.ix_(A, A)]); Sf = H1(P[np.ix_(qf <= Q, qf <= Q)])
    Po = proj(Yo, mu); So = H1(Po[np.ix_(qo <= Q, qo <= Q)])
    check(abs(Su - Sf - So) < 1e-9, f"L={L}: S([-Q,Q]) = S(folded) + S(odd) exactly (diff {_fl(Su - Sf - So)})")
    print(f"    L={L}: S(folded) = {Sf:.5f}, S(odd) = {So:.5f}, difference {Sf - So:+.2e}")
    ratios[L] = abs(Sf - So)
check(all(r[0] < 0.5 for k, r in ratios.items() if isinstance(k, tuple)), "corner comparison: ||chi_N(P-P_arc)chi_N|| <= 0.5 N^2/L on every row")
check(all(r[1] < 1.5 for k, r in ratios.items() if isinstance(k, tuple)), "reflected block: norm <= 1.5 N/L on every row")
check(max(ratios[L] for L in (400, 800, 1600)) < 0.02, "equal scales: |S(folded) - S(odd)| < 0.02 (oscillating corrections)")
print("\nALL PASS" if not FAIL else "\nSOME FAIL")
raise SystemExit(1 if FAIL else 0)
