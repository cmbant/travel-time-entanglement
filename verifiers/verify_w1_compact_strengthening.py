"""Focused regressions for W1's compact strengthening (not an asymptotic certificate)."""
from fractions import Fraction as F
import numpy as np
from scipy.linalg import expm
from scipy.special import airy, loggamma, xlogy

rng = np.random.default_rng(284)

def op(a):
    return np.linalg.norm(a, 2)

def haar(n):
    q, _ = np.linalg.qr(rng.normal(size=(n, n)))
    return q

def entropy(t, n):
    t = np.clip(t, 0, 1)
    if n == 1:
        return -xlogy(t, t) - xlogy(1-t, 1-t)
    return np.log(t**n+(1-t)**n)/(1-n)

# The Schur multiplier uses square-summable inverse gaps, not an l1 row bound.
for N in (8, 32, 80):
    x = np.cumsum(1+rng.random(N))
    a = rng.normal(size=(N,N))
    a = (a+a.T)/2
    off = a-np.diag(np.diag(a))
    assert op(off) <= np.pi/np.sqrt(3)*op((x[:,None]-x)*a)+1e-12
    # The calibrated residual controls an individual eigenvector through its gap.
    v = haar(N)
    A = (v*x)@v.T
    u = v[:,N//2]+1e-4*v[:,0]
    u /= np.linalg.norm(u)
    mu = u@A@u
    gap = min(abs(np.delete(x,N//2)-mu))
    assert np.sqrt(max(0,1-(u@v[:,N//2])**2)) <= np.linalg.norm(A@u-mu*u)/gap+1e-10
print('PASS inverse-gap Schur and residual regressions')

# Concave capped entropy perturbation, including noncommuting contractions.
for N in (5, 17):
    for _ in range(12):
        U,V = haar(N),haar(N)
        A = (U*rng.random(N))@U.T
        B = (V*rng.random(N))@V.T
        d = np.abs(np.linalg.eigvalsh(A-B))
        for n in (0.3,0.7,1):
            diff = abs(sum(entropy(np.linalg.eigvalsh(A),n))-sum(entropy(np.linalg.eigvalsh(B),n)))
            assert diff <= sum(entropy(np.minimum(d,.5),n))+1e-12
print('PASS capped trace-entropy inequality')

# Exact particle-hole symmetry for the finite half-integer Fourier model.
N=32
x=np.arange(N)/N
freq=np.arange(-N//2,N//2)+.5
U=np.exp(2j*np.pi*x[:,None]*freq)/np.sqrt(N)
P=U[:,freq>0]@U[:,freq>0].conj().T
S=np.r_[np.arange(2,9),np.arange(15,25)]
T=P[np.ix_(S,S)]
I=np.eye(len(S))
assert op(T.conj()-(I-T))<1e-12
for z in (-.01,-.2,-2):
    assert op(np.linalg.inv(z*I-T)+np.linalg.inv((1-z)*I-T).conj())<1e-9
print('PASS half-integer particle-hole resolvent symmetry')

# Affine subtraction and endpoint estimate are checked with exact rationals.
for z in (F(-1,100),F(-1,2),F(2),F(100)):
    def r(t): return 1/(z-t)-1/z
    for t in (F(0),F(1,100),F(1,2),F(99,100),F(1)):
        v=r(t)-t*r(F(1))
        assert v == -t*(1-t)/(z*(z-1)*(z-t))
        if z<0:
            y=-z
            assert abs(v)**2 <= y**-3*t*(1-t) # p=1/2
    assert r(F(1)) != 0 # unnormalized integrand need not vanish at the endpoint
print('PASS affine-normalized resolvent algebra and endpoint bound')

# Balancing the corner and matching errors, and the strict-negative count.
for c in (F(1,100),F(1,18),F(1,10),F(3,25)):
    a=(1-2*c)/3
    assert a-2*c == 1-4*c-2*a == (1-8*c)/3 > 0
for t in (F(-1,2),F(0),F(1,3),F(1),F(7,2)):
    m=-10
    r0=sum(F(j)<t for j in range(m+1,11))
    ceil=-((-t.numerator)//t.denominator)
    assert r0 == ceil-1-m
    assert r0+t-ceil+F(1,2) == t-m-F(1,2)
# On a fixed horizontal line the modulus of the gamma ratio grows as |u|^(2y).
for y in (.1,.25,.4):
    u=np.array([0.,1.,10.,100.,1000.])
    q=np.exp(np.real(loggamma(.5+y+1j*u)-loggamma(.5-y+1j*u)))
    assert np.max(q/(1+u)**(2*y))<3
print('PASS phase balance, zero-level indexing and gamma ratio regressions')

# Airy mean from the closed formula: the O(1) oscillatory remainder is bounded.
U=np.geomspace(1,10000,100)
a,ap,_,_=airy(-U)
mean=(2*U**2*a*a+2*U*ap*ap-a*ap)/3
assert np.max(abs(mean-2*U**1.5/(3*np.pi)))<1
print('PASS Airy mean cancellation')

# J/W1 bridge: perturb the projector, then compare occupation square roots
# and transition singular values. Padding is important for both spectra.
for N in (12,40):
    U=haar(N)
    Q=U[:,:N//2]@U[:,:N//2].T
    M=rng.normal(size=(N,N)); V=expm(1e-4*(M-M.T))
    R=V@Q@V.T
    delta=op(R-Q)
    k=N//3
    a=np.clip(np.linalg.eigvalsh(Q[:k,:k]),0,1)
    b=np.clip(np.linalg.eigvalsh(R[:k,:k]),0,1)
    assert np.max(abs(np.sqrt(a)-np.sqrt(b)))<=delta+1e-10
    assert np.max(abs(np.sqrt(1-a)-np.sqrt(1-b)))<=delta+1e-10
    assert np.all(abs(a-b)<=2*delta*np.sqrt(np.minimum(a,1-a))+delta**2+1e-12)
    s=np.linalg.svd(Q[k:,:k],compute_uv=False)
    t=np.linalg.svd(R[k:,:k],compute_uv=False)
    assert np.max(abs(s-t))<=delta+1e-12
    assert np.allclose(np.sort(s*s),np.sort(a*(1-a)),atol=1e-12)
print('PASS sharp-filling projection stability and transition spectrum')

# Fixed-rank resonance: the low-rank update is not a separate additive spectrum.
U=haar(24)
P0=U[:,:7]@U[:,:7].T
V=U[:,7:10]
W=np.arange(0,24,2)
C0=P0[np.ix_(W,W)]
B=V[W,:]
C=C0+B@B.T
for theta in (-2.5,.2,1.4):
    z=np.exp(1j*theta)-1
    A=np.eye(len(W))+z*C0
    lhs=np.linalg.det(np.eye(len(W))+z*C)
    rhs=np.linalg.det(A)*np.linalg.det(np.eye(3)+z*B.T@np.linalg.solve(A,B))
    assert abs(lhs-rhs)<1e-12
print('PASS fixed-rank resonance determinant update')
