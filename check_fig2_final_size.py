"""Check the stored outbreak sizes of the age-structured SEAIR model against
the multi-type final-size equation, which is exact for this model."""
import json
import numpy as np
from scipy.integrate import solve_ivp
from get_contact_matrix import countries, load_contact_data

def final_size(C, N, R0, i0=1e-13, w=2.5):
    # infections in i caused per infected j: K_ij = w c C_ij N_i / N_j ; choose c such that rho(K) = R0
    K0 = w*C*N[:,None]/N[None,:]
    c = R0/np.max(np.abs(np.linalg.eigvals(K0)))
    z = np.ones(len(N))
    for it in range(2000000):
        znew = 1-(1-i0)*np.exp(-w*c*C.dot(z))
        if np.max(np.abs(znew-z)) < 1e-15:
            break
        z = znew
    else:
        raise RuntimeError('fixed-point iteration did not converge')
    return (z*N).sum()/N.sum(), c

def ode_final_size(C, N, R0, c, i0=1e-13):
    n = len(N)
    def f(t, y):
        S, E, A, I = y[:n], y[n:2*n], y[2*n:3*n], y[3*n:4*n]
        lam = c*C.dot((I+0.5*A)/N)*S
        return np.concatenate([-lam, lam-E, E-A, A-0.5*I])
    y0 = np.concatenate([N*(1-i0), np.zeros(n), np.zeros(n), N*i0])
    sol = solve_ivp(f, [0, 2e5], y0, method='LSODA', rtol=1e-10, atol=1e-18*N.sum())
    return 1-sol.y[:n,-1].sum()/N.sum()

stored = json.load(open('result_data/outbreak_size_for_countries.json'))
print(f"{'country':16s} {'R0':>6} {'stored':>9} {'final-size eq':>14} {'direct ODE':>11}   max |stored - eq| for the other 59 points")
for s in stored:
    C, N = load_contact_data(s['countrycode'])
    C = np.array(C, float); N = np.array(N, float)
    R = np.array(s['R0']); Om = np.array(s['Omega'])
    eq = np.array([final_size(C, N, r)[0] for r in R])
    c = final_size(C, N, R[0])[1]
    print(f"{s['country']:16s} {R[0]:6.3f} {Om[0]:9.5f} {eq[0]:14.5f} {ode_final_size(C, N, R[0], c):11.5f}   {np.max(np.abs(Om[1:]-eq[1:])):.2e} (worst at R0 = {R[1:][np.argmax(np.abs(Om[1:]-eq[1:]))]:.2f})")
