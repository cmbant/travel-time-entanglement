#!/usr/bin/env python3
"""Reproduce the four-panel folded-Racah figure (fig:spectra of notes/racah_chain.tex, figures/w1_spectrum_variance.pdf);
finite spectra are numerical evidence only. The figure was in the W1 paper until the folded Racah chain moved to
notes/racah_chain.tex, which it now illustrates (thm:cal, thm:racah, the Racah instance of thm:edge in sec:racahedge).

No asymptotic theorem is certified here. The negative control distinguishes the
open-boundary variance scale from a scale smaller by two. PDF metadata is fixed.
"""
# log: verify_w1_manuscript_figure.txt
import os
for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '1'
from pathlib import Path
import math
import numpy as np
from scipy.linalg import eigh_tridiagonal, eigvalsh
from scipy.special import airy, expit
from numpy.polynomial.legendre import leggauss
import logging
os.environ['MPLCONFIGDIR'] = __import__("tempfile").gettempdir() + "/mplconfig"
logging.getLogger('matplotlib.font_manager').setLevel(logging.ERROR)
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]


def chain(L):
    q = np.arange(0, L+1, 2, dtype=float)
    d = (L*(L+1)-q*q)/2
    t = np.sqrt((L-q[:-1])*(L-q[:-1]-1)*(L+q[:-1]+1)*(L+q[:-1]+2))/4
    t[0] *= math.sqrt(2)
    return q, d, t


def bulk(L, alpha=.4, beta=.5):
    q, d, t = chain(L)
    Q, R = 2*round(alpha*L/2), 2*round(beta*L/2)
    a, b = Q/L, R/L
    _, U = eigh_tridiagonal(d, t, select='i', select_range=(0, R//2))
    k = Q//2+1
    UA = U[:k]
    C = UA@UA.T
    var = float(np.trace(C)-np.sum(C*C))
    mq, mr = Q*Q+2*Q+2, R*R+2*R+2
    omega = 4*math.sqrt(mq*mr*(L*(L+1)-mq-mr))
    hd = 2*(q[:k]**2-mq)*(d[:k]-mr)/omega
    ho = (q[:k-1]**2+q[1:k]**2-2*mq)*t[:k-1]/omega
    xi, Z = eigh_tridiagonal(hd, ho, select='v', select_range=(-2, 2))
    occ = np.sum((UA.T@Z)**2, axis=0)
    assert np.max(abs(C@Z-Z*occ)) < 1e-9
    F = 4*a*b*(1-a*a-b*b)**1.5/((1-a*a)*(1-b*b))
    pred = (math.log(L*F)+1+np.euler_gamma)/(2*math.pi**2)
    # BBEPV's local inverse-temperature normalization in our sign convention:
    # T_BBEPV = {X-mq,Y-mr}/2, |{X,Y}| = omega.
    bbepv_energy = -2*math.pi*(omega*xi/2)/omega
    assert np.max(abs(bbepv_energy+math.pi*xi)) < 1e-14
    wrong = (math.log(L*F/2)+1+np.euler_gamma)/(2*math.pi**2)
    shift = math.log(2)/(2*math.pi**2)
    assert abs((pred-wrong)-shift) < 1e-14
    assert abs(var-pred) < shift/4 and abs(var-wrong) > shift/2
    print(f'NUMERICAL bulk L={L}: variance={var:.9f}, O(1) prediction={pred:.9f}, '
          f'max occupation error={max(abs(occ-expit(math.pi*xi))):.3e}')
    return xi, occ, var, pred


def ai_data(u):
    z, w = leggauss(140)
    s = u+(z+1)*(16-u)/2
    w = w*(16-u)/2
    A, B, _, _ = airy(s)
    diff = s[:, None]-s[None, :]
    np.fill_diagonal(diff, 1)
    K = (A[:, None]*B[None, :]-B[:, None]*A[None, :])/diff
    np.fill_diagonal(K, B*B-s*A*A)
    ev = eigvalsh(np.sqrt(w[:, None]*w[None, :])*K)[::-1]
    au, bu, _, _ = airy(u)
    mean = (2*u*u*au*au-2*u*bu*bu-au*bu)/3
    assert abs(np.dot(w, np.diag(K))-mean) < 1e-10
    return ev, mean


def main():
    import w1_figcommon as C   # shared W1 figure style (serif, Okabe-Ito, 7.0 in)
    C.style()
    fig, ax = plt.subplots(2, 2, figsize=(C.W2, 4.9), constrained_layout=True)
    sizes = (400, 800, 1600, 2400)
    rows = [bulk(L) for L in sizes]
    xx = np.linspace(-2, 2, 300)
    ax[0, 0].plot(xx, expit(math.pi*xx), '-', color=C.BLACK, lw=0.8,
                  label=r'logistic law $(1+\mathrm{e}^{-\pi\xi})^{-1}$')
    for L, (xi, occ, _, _) in zip(sizes[::2], rows[::2]):
        ax[0, 0].plot(xi, occ, 'o' if L == sizes[0] else 's', ms=3, mfc='none',
                      color=C.BLUE if L == sizes[0] else C.RED, label=f'$L={L}$')
    ax[0, 0].set(xlabel=r'normalized Heun eigenvalue $\xi$', ylabel='occupation')
    ax[0, 0].legend(loc='upper left')
    av = np.array([r[2]-math.log(L)/(2*math.pi**2) for L, r in zip(sizes, rows)])
    pv = rows[-1][3]-math.log(sizes[-1])/(2*math.pi**2)
    ax[0, 1].plot(sizes, av, 'o-', ms=3.5, color=C.BLUE, label='finite chain')
    ax[0, 1].axhline(pv, color=C.BLACK, lw=0.8, label=r'$[\log F+1+\gamma_E]/2\pi^2$ (theorem, $L=2400$)')
    ax[0, 1].axhline(pv-math.log(2)/(2*math.pi**2), color=C.RED, ls='--', lw=0.8,
                     label=r'control $F\to F/2$ (rejected)')
    ax[0, 1].set(xlabel=r'$L$', ylabel=r'$V_L-\log L/(2\pi^2)$', ylim=(0.0, 0.065))
    ax[0, 1].legend(loc='center right')
    edge_sizes = (600, 1200)
    requested = np.linspace(-3, 2, 11)
    for L in edge_sizes:
        q, d, t = chain(L)
        R = 2*round(.6*L/2)
        mr = R*R+2*R+2
        _, U = eigh_tridiagonal(d, t, select='i', select_range=(R//2+1, L//2))
        qm = math.sqrt(L*(L+1)-mr)
        ell = (mr/(2*qm))**(1/3)
        us, means, largest, ai_means, ai_largest = [], [], [], [], []
        variances, ai_variances = [], []
        for target in requested:
            Q = 2*round((qm+ell*target-1)/2)
            u = (Q+1-qm)/ell  # actual spatial midgap, not the requested cut
            B = U[Q//2+1:]
            K = B@B.T
            finite = eigvalsh(K)[::-1]
            cont, mean = ai_data(u)
            us.append(u); means.append(float(np.trace(K))); largest.append(finite[0])
            ai_means.append(mean); ai_largest.append(cont[0])
            variances.append(float(np.trace(K)-np.sum(K*K)))
            ai_variances.append(float(np.sum(cont*(1-cont))))
        marker = 'o' if L == edge_sizes[0] else 's'
        col = C.BLUE if L == edge_sizes[0] else C.RED
        ax[1, 0].plot(us, largest, marker, ms=3, mfc='none', color=col, label=f'$L={L}$')
        ax[1, 1].plot(us, means, marker, ms=3, mfc='none', color=col, label=f'mean, $L={L}$')
        ax[1, 1].plot(us, variances, '^' if L == 600 else 'v', ms=3,
                      color=C.GREEN, mfc='none', label=f'variance, $L={L}$')
        print(f'NUMERICAL edge L={L}: max largest-eigenvalue error='
              f'{max(abs(np.array(largest)-ai_largest)):.3e}, '
              f'max defect-mean error={max(abs(np.array(means)-ai_means)):.3e}, '
              f'max variance error={max(abs(np.array(variances)-ai_variances)):.3e}')
    dense = np.linspace(-3.2, 2.3, 70)
    vals = [ai_data(u) for u in dense]
    ax[1, 0].plot(dense, [v[0][0] for v in vals], '-', color=C.BLACK, lw=0.8, label='Airy kernel')
    ax[1, 1].plot(dense, [v[1] for v in vals], '-', color=C.BLACK, lw=0.8, label=r'$\mathsf{N}_{\rm Ai}(u)$')
    ax[1, 1].plot(dense, [np.sum(v[0]*(1-v[0])) for v in vals], color=C.GREEN,
                   ls='--', lw=0.8, label=r'$\mathrm{Tr}\,K_u(1-K_u)$')
    ax[1, 0].set(xlabel=r'edge coordinate $u$ (actual rounded cut)', ylabel='largest defect occupation')
    ax[1, 1].set(xlabel=r'edge coordinate $u$ (actual rounded cut)', ylabel='defect mean and variance')
    ax[1, 0].legend(loc='upper right')
    ax[1, 1].legend(loc='upper right', ncol=1)
    for a, t in zip(ax.ravel(), ('(a)', '(b)', '(c)', '(d)')):
        C.label(a, t, x=-0.02 if t in ('(a)', '(c)') else -0.02)
    out = ROOT/'paper/figures/w1_spectrum_variance.pdf'
    fig.savefig(out, metadata={'CreationDate': None, 'ModDate': None,
                               'Creator': 'W1 deterministic figure'})
    plt.close(fig)
    print('NEGATIVE CONTROL: replacing F by F/2 shifts variance by log(2)/(2*pi^2); rejected')
    print('BBEPV normalization: -2*pi*(Omega*xi/2)/Omega = -pi*xi')
    print('figure=paper/figures/w1_spectrum_variance.pdf')
    print('RESULT=PASS (numerical illustration; no asymptotic certification)')


if __name__ == '__main__':
    main()
