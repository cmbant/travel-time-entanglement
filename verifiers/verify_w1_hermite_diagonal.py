#!/usr/bin/env python3
"""verify_w1_hermite_diagonal.py -- numerical evidence for a research note lem:Hkernel(c):
   C_nn = int_{-inf}^{x0} phi_n^2,  x0 = xi sqrt(2N) = sqrt(2N) cos(phi):
   |C_nn - (1 - t_n/pi)| <= C/N  and  |C_nn - (1 - phi/pi)| <= C(|n-N|+1)/N   (|n-N| <= N^{1/2}).
(phi = pi/2 is exact by parity: C_nn = 1/2.)
Checks: [1] N |C_nn-(1-t_n/pi)| bounded and flat in N for phi in {pi/3, pi/2, 2pi/3, 0.4}, offsets k = n-N in {0, N^{1/2}};
        [2] N |C_nn-(1-phi/pi)|/(|k|+1) bounded and flat;
        [3] negative controls: the complementary value phi/pi is off by O(1); the old bound's scale N^{1/4}|err| -> 0.
Hermite functions by the three-term recurrence with a running log-scale (no underflow); trapezoid rule on [-sqrt(2n+1)-12, x0]."""
import numpy as np, time, sys

def psi_sq(ns, x):
    s = -x**2/2; pm = np.zeros_like(x); pc = np.full_like(x, np.pi**-0.25); out = {}
    for n in range(0, max(ns)+1):
        if n in ns: out[n] = pc**2*np.exp(2*s)
        pn = np.sqrt(2/(n+1))*x*pc - np.sqrt(n/(n+1))*pm
        pm, pc = pc, pn
        big = np.abs(pc) > 1e50
        if big.any():
            f = np.where(big, 1e-50, 1.0); pm *= f; pc *= f; s += np.where(big, np.log(1e50), 0.0)
    return out

def Cnn(N, phi, ks):
    x0 = np.sqrt(2*N)*np.cos(phi)
    x = np.linspace(-np.sqrt(2*(N+max(ks))+1)-12, x0, int(300*np.sqrt(N))+1)
    w = np.full(len(x), x[1]-x[0]); w[0] = w[-1] = w[0]/2
    P = psi_sq([N+k for k in ks], x)
    return x0, {k: float(np.sum(w*P[N+k])) for k in ks}

t0 = time.time(); ok = True
Ns = [200, 800, 3200, 12800]
print("phi      N     k   N|C-(1-t_n/pi)|   N|C-(1-phi/pi)|/(k+1)   N^{1/4}|C-(1-phi/pi)|   |C-phi/pi|")
worst1 = worst2 = 0.0; ctrl = []
for phi in [np.pi/3, np.pi/2, 2*np.pi/3, 0.4]:
    rows1 = []
    for N in Ns:
        ks = [0, int(N**0.5)]
        x0, C = Cnn(N, phi, ks)
        for k in ks:
            tn = np.arccos(x0/np.sqrt(2*(N+k)+1))
            e1 = N*abs(C[k]-(1-tn/np.pi)); e2 = N*abs(C[k]-(1-phi/np.pi))/(k+1)
            e3 = N**0.25*abs(C[k]-(1-phi/np.pi)); e4 = abs(C[k]-phi/np.pi)
            worst1 = max(worst1, e1); worst2 = max(worst2, e2)
            if k == 0 and abs(phi-np.pi/2) > 1e-9: ctrl.append(e4)
            if k == 0: rows1.append(e3)
            print(f"{phi:5.3f} {N:6d} {k:5d}   {e1:12.4f}   {e2:18.4f}   {e3:20.5f}   {e4:10.4f}")
    if abs(phi-np.pi/2) > 1e-9 and not rows1[-1] < rows1[0]: ok = False; print("FAIL: N^{1/4} err not decreasing", phi)
print(f"[1] max N|C_nn-(1-t_n/pi)| = {worst1:.3f}  (bounded: {'PASS' if worst1 < 1.0 else 'FAIL'})"); ok &= worst1 < 1.0
print(f"[2] max N|C_nn-(1-phi/pi)|/(|n-N|+1) = {worst2:.3f}  ({'PASS' if worst2 < 1.0 else 'FAIL'})"); ok &= worst2 < 1.0
print(f"[3] negative control |C_nn - phi/pi| >= {min(ctrl):.3f} for phi != pi/2 ({'PASS' if min(ctrl) > 0.1 else 'FAIL'})"); ok &= min(ctrl) > 0.1
print(f"runtime {time.time()-t0:.1f} s")
print("ALL PASS" if ok else "SOME FAILED"); sys.exit(0 if ok else 1)
