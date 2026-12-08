"""Shared helpers for the W1 main-text figure generators (verify_w1_physics_fig*.py).

Not a verifier: style, the assertion helper, and the chain constructions copied (unchanged in substance) from the existing
W1 verifiers verify_w1_smooth_critical.py, verify_w1_cb_offset.py, verify_w1_cb_commutator_sharp.py,
verify_w1_cb_trap_doublet.py and verify_w1_manuscript_figure.py, so that the figures are drawn from the same chains the
paper's statements are checked on.  Figure size: single column 3.4 in, double column 7.0 in.
"""
import logging
import math
import os
from pathlib import Path

for _k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_k, '2')
ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault('MPLCONFIGDIR', __import__("tempfile").gettempdir() + "/mplconfig")
logging.getLogger('matplotlib.font_manager').setLevel(logging.ERROR)

import matplotlib  # noqa: E402

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import warnings  # noqa: E402
from scipy.integrate import IntegrationWarning, quad  # noqa: E402

warnings.filterwarnings('ignore', category=IntegrationWarning)   # endpoint roundoff in the travel-time quadrature (error < 1e-11, checked)

FIGDIR = ROOT / 'paper/figures'
GAMMA = float(np.euler_gamma)
SLOPE = 1 / (2 * np.pi ** 2)                     # coefficient of log L in the number variance
W1, W2 = 3.4, 7.0                               # column widths in inches

# Okabe-Ito colour-blind-safe palette
BLACK, ORANGE, SKY, GREEN, YELLOW, BLUE, RED, PURPLE = (
    '#000000', '#E69F00', '#56B4E9', '#009E73', '#F0E442', '#0072B2', '#D55E00', '#CC79A7')
GREY = '#767676'


def style():
    plt.rcParams.update({
        'font.family': 'serif', 'font.serif': ['STIXGeneral', 'DejaVu Serif'], 'mathtext.fontset': 'stix',
        'font.size': 8, 'axes.labelsize': 8, 'axes.titlesize': 8, 'legend.fontsize': 6.5, 'xtick.labelsize': 7,
        'ytick.labelsize': 7, 'axes.linewidth': 0.6, 'xtick.major.width': 0.6, 'ytick.major.width': 0.6,
        'xtick.major.size': 2.5, 'ytick.major.size': 2.5, 'xtick.direction': 'in', 'ytick.direction': 'in',
        'lines.linewidth': 1.0, 'lines.markersize': 3.0, 'axes.spines.top': False, 'axes.spines.right': False,
        'legend.frameon': False, 'legend.handlelength': 1.6, 'legend.borderaxespad': 0.2,
        'pdf.fonttype': 42, 'savefig.dpi': 300,
    })


def label(ax, tag, x=-0.02, y=1.02):
    """Bold panel label '(a)' above the top-left corner of an axes."""
    ax.text(x, y, tag, transform=ax.transAxes, fontsize=9, fontweight='bold', va='bottom', ha='right')


def save(fig, name):
    out = FIGDIR / name
    FIGDIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, metadata={'CreationDate': None, 'ModDate': None, 'Creator': 'W1 deterministic figure'})
    plt.close(fig)
    print(f'figure=paper/figures/{name}')


class Checker:
    """check(name, cond, info): print PASS/FAIL; .ok is the conjunction."""

    def __init__(self):
        self.ok = True

    def __call__(self, name, cond, info=''):
        self.ok &= bool(cond)
        print(('PASS ' if cond else 'FAIL ') + name + (' : ' + info if info else ''))

    def finish(self, text='numerical illustration; claim classes in a research note'):
        print('RESULT=' + ('PASS' if self.ok else 'FAIL') + f' ({text})')
        raise SystemExit(0 if self.ok else 1)


# ----------------------------------------------------------------------------------------------------- chains
def chain_cb(L, kind, mu=None, cut=None):
    """Chains H, A, B, R of verify_w1_cb_offset.py (a[i] is the link (i+1,i+2)); returns a, b, mu, n0."""
    n = np.arange(1, L + 1)
    s = n / L
    if kind == 'H':
        a, b, m0, c0 = np.ones(L), np.zeros(L), 0.3, 0.5
    elif kind == 'A':
        a, b, m0, c0 = 1 + 0.3 * np.sin(2 * np.pi * s) ** 2, 0.3 * np.cos(s), 0.2, 0.5
    else:
        a, b, m0, c0 = 1 + 0.4 * s + 0.2 * np.sin(3 * s), 0.5 * s ** 2 - 0.2 * np.cos(2 * s), 0.15, 0.37
        if kind == 'R':
            rng = np.random.default_rng(1)
            a = a + 4 * L ** -2 * rng.uniform(-1, 1, L)
            b = b + 4 * L ** -2 * rng.uniform(-1, 1, L)
    return a[:-1], b, (m0 if mu is None else mu), int((c0 if cut is None else cut) * L)


def chain_sharp(L, kind):
    """Chains S, G, K, N2, N15 of verify_w1_cb_commutator_sharp.py; returns a, b, mu, n0, nJ."""
    n = np.arange(1, L + 1)
    s = n / L
    nJ = None
    if kind == 'S':
        a, b = 1 + 0.3 * np.sin(2 * np.pi * s) ** 2, 0.3 * np.cos(s)
    elif kind == 'G':
        a, b = 1 + 0.2 * s + 0.1 * np.sin(3 * s), 0.4 * np.cos(2 * s) + 0.1 * s
    elif kind == 'K':
        a, b = 1 + 0.3 * np.abs(s - 0.3), 0.3 * np.cos(s) + 0.2 * np.abs(s - 0.3)
        nJ = int(round(0.3 * L))
    else:   # N2 / N15: chain S plus independent noise of size L^-2 / L^-3/2
        a, b = 1 + 0.3 * np.sin(2 * np.pi * s) ** 2, 0.3 * np.cos(s)
        rng = np.random.default_rng(3)
        eps = L ** -2.0 if kind == 'N2' else L ** -1.5
        a, b = a + eps * rng.uniform(-1, 1, L), b + eps * rng.uniform(-1, 1, L)
    return a[:-1], b, 0.2, L // 2, nJ


def tt_setup(a, b, mu, n0, linear=False, vectors=True):
    """Fermi projector, travel-time profile and commutant of def:tt (link-centred weights) for a Jacobi matrix (a, b).

    linear=True replaces cos(pi tau) by the linear ramp n0 + 1/2 - n (the naive candidate of rem:centrallaw).
    Returns a dict with E, V, kF, muF, th, tau, g, T, P, A (corner block), Om, F (so that L F = N F), N, n0.
    """
    N = len(b)
    Y = np.diag(b) + np.diag(a, 1) + np.diag(a, -1)
    if vectors:
        E, V = np.linalg.eigh(Y)
    else:
        from scipy.linalg import eigvalsh_tridiagonal
        E, V = eigvalsh_tridiagonal(b, a), None
    kF = int(np.sum(E <= mu))
    muF = 0.5 * (E[kF - 1] + E[kF])
    ab = np.empty(N)
    ab[0], ab[-1] = a[0], a[-1]
    ab[1:-1] = np.sqrt(a[1:] * a[:-1])
    th = np.arccos((muF - b) / (2 * ab))
    w = 1 / (2 * ab * np.sin(th))
    wl = np.concatenate([[w[0]], w, [w[-1]]])
    varpi = 0.5 * (wl[1:] + wl[:-1])
    tau = np.cumsum(varpi)[:-1] / varpi.sum()
    c = np.cos(np.pi * tau)
    g = c - 0.5 * (c[n0 - 1] + c[n0])
    if linear:
        g = (n0 + 0.5 - np.arange(1, N + 1)).astype(float)
    tc = 0.5 * (tau[n0 - 1] + tau[n0])
    dl = tau[n0] - tau[n0 - 1]
    F = 4 / np.pi * np.sin(th[n0 - 1]) * np.sin(np.pi * tc) / (N * dl)
    out = dict(E=E, V=V, kF=kF, muF=muF, th=th, tau=tau, g=g, N=N, n0=n0, F=F, tc=tc, dl=dl, Y=Y)
    if vectors:
        H = Y - muF * np.eye(N)
        T = g[:, None] * H + H * g[None, :]
        A = T[:n0, :n0]
        out.update(T=T, P=V[:, :kF] @ V[:, :kF].T, A=A, Om=2 * np.sin(th[n0 - 1]) * A[n0 - 1, n0 - 2])
    return out


def variance(lam):
    lam = np.asarray(lam)
    return float(np.sum(lam * (1 - lam)))


def logits(lam, lo=1e-13):
    t = lam[(lam > lo) & (lam < 1 - lo)]
    return np.sort(np.log((1 - t) / t))


def prefix_variance(U, cuts):
    """V(n0) = Tr C - Tr C^2 with C = U[:n0] U[:n0]^T for the sorted list `cuts` (number of sites in the block).

    U holds the occupied eigenvectors as columns.  Uses Tr C^2 = Tr G^2 with the k x k Gram matrix G = U[:n0]^T U[:n0],
    accumulated in blocks between consecutive cuts.
    """
    k = U.shape[1]
    G = np.zeros((k, k))
    out, prev = {}, 0
    for n0 in sorted(cuts):
        blk = U[prev:n0]
        G += blk.T @ blk
        out[n0] = float(np.trace(G) - np.sum(G * G))
        prev = n0
    return out


def airy_variance(u, top=14.0):
    """Tr K_u (1 - K_u) and Tr K_u for the Airy kernel on (u, infinity) (Gauss-Legendre Nystrom, thm:edge)."""
    from numpy.polynomial.legendre import leggauss
    from scipy.special import airy
    n = max(150, int(80 + 4.5 * abs(u)))
    z, w = leggauss(n)
    s = u + (z + 1) * (top - u) / 2
    w = w * (top - u) / 2
    Ai, Aip, _, _ = airy(s)
    d = s[:, None] - s[None, :]
    np.fill_diagonal(d, 1)
    K = (Ai[:, None] * Aip[None, :] - Aip[:, None] * Ai[None, :]) / d
    np.fill_diagonal(K, Aip ** 2 - s * Ai ** 2)
    ev = np.linalg.eigvalsh(np.sqrt(w[:, None] * w[None, :]) * K)
    return float(np.sum(ev * (1 - ev))), float(np.sum(ev))


# ------------------------------------------------------------------------------------------------- travel time
class Orbit:
    """Fermi-energy orbit of the continuum chain (A, B, mu) between its two turning points x_-, x_+ (a = A is constant for T)."""

    def __init__(self, A, B, mu, xm, xp):
        self.A, self.B, self.mu, self.xm, self.xp = A, B, mu, xm, xp
        self.c, self.h = 0.5 * (xm + xp), 0.5 * (xp - xm)
        self.T = self.travel(math.pi)

    def v2(self, x):
        return 4 * self.A(x) ** 2 - (self.mu - self.B(x)) ** 2

    def travel(self, s0):
        # x = c - h cos s removes the inverse-square-root endpoint singularities of 1/v
        f = lambda s: self.h * math.sin(s) / math.sqrt(max(self.v2(self.c - self.h * math.cos(s)), 1e-300))
        return quad(f, 0, s0, epsabs=1e-13, epsrel=1e-12, limit=500)[0]

    def Lambda(self, x0, N):
        """log(L F) of eq:ttphase for a cut at x0 with the travel time taken over the whole orbit."""
        tau = self.travel(math.acos((self.c - x0) / self.h)) / self.T
        return math.log(2 * self.v2(x0) / (math.pi * self.A(x0)) * math.sin(math.pi * tau) * N * self.T)


def trap_orbit(muF, V0):
    """Orbit of the harmonic trap a = 1, b = V0 (2x - 1)^2 at Fermi level muF."""
    xm = 0.5 * (1 - math.sqrt((muF + 2) / V0))
    return Orbit(lambda x: 1.0, lambda x: V0 * (2 * x - 1) ** 2, muF, xm, 1 - xm)




def trap_data(N, V0, mu0):
    """Occupied eigenvectors of the lattice trap a_n = 1, b_n = V0 (2n/N - 1)^2 (n = 1..N), k = #{E <= mu0}, midgap Fermi level."""
    from scipy.linalg import eigh_tridiagonal, eigvalsh_tridiagonal
    n = np.arange(1, N + 1)
    b, a = V0 * (2 * n / N - 1) ** 2, np.ones(N - 1)
    E = eigvalsh_tridiagonal(b, a)
    k = int(np.sum(E <= mu0))
    muF = 0.5 * (E[k - 1] + E[k])
    _, U = eigh_tridiagonal(b, a, select='i', select_range=(0, k - 1))
    return U, k, muF
