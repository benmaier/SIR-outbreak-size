import numpy as np
import matplotlib.pyplot as pl

from theory import (
        sigmoid_final,
        new_final,
        complicated_new_final
    )

from SEAIR_age_structured import exact_SIR_Omega

def Omega_1(R0):
    return 1-1/(2*R0-1)

def Omega_quadr(R0):
    return 2*(R0-1) - (8/3)*(R0-1)**2

R0 = np.linspace(1,1.8,1001)
dR = R0[1]-R0[0]

fig, ax = pl.subplots(1,3,figsize=(12,5))

for func,lab in [
            (exact_SIR_Omega, 'exact'),
            (sigmoid_final, 'sigmoid'),
            (Omega_1, 'Omega1'),
            (new_final, 'Omega2'),
            (complicated_new_final,'Omega4'),
            (Omega_quadr,'Taylor O(3)'),
        ]:
    res = func(R0)
    dydx = np.diff(res)/dR
    d2ydx2 = np.diff(dydx)/dR

    ax[0].plot(R0, res)
    ax[1].plot(R0[1:], dydx,label=lab)
    ax[2].plot(R0[1:-1], d2ydx2,label=lab)

ax[2].legend()

for a in ax:
    a.set_xlabel('R0')

ax[0].set_ylabel('Omega')
ax[1].set_ylabel('dOmega/dR0')
ax[2].set_ylabel('d^2Omega/dR0^2')

fig.tight_layout()
pl.show()
