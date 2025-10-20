import numpy as np
from scipy.stats import gamma
from scipy.integrate import simpson

import matplotlib.pyplot as pl

Tg = 1
shape = 3
scale = Tg / shape

I0 = 0.2
R0 = 2
S0 = 1-I0

dt = 0.01
cutoff = 6*Tg
n_cutoff = int(cutoff/dt)

S_init = np.ones(n_cutoff+1)
#S_init *= 1-I0
S_init[-1] = I0
print(len(S_init))

Tmax = 50*Tg
Nstep = int(Tmax / dt)
t = np.linspace(0,Tmax,Nstep+1)
tau = np.linspace(0,cutoff,n_cutoff+1)



g_th = gamma(shape, scale=scale).pdf
g = g_th(tau)
g /= np.trapz(g,dx=dt)

pl.plot(tau, g)
pl.show()


S = S_init.tolist()

F = []

for i, _t in enumerate(t):

    _S = np.array(S[i:i+n_cutoff+1][::-1])
    #print(_S)
    integrand = g * (1-_S)
    integral = np.trapz(integrand, dx=dt)
    new_ln_S = -R0 * integral
    new_S = S0 * np.exp(new_ln_S)

    S.append(new_S)
    F.append(integral)

S = np.array(S[n_cutoff+1:])



I = 1 - S -F

pl.plot(t, S)
pl.plot(t, F)
pl.plot(t, I)
pl.plot(t, np.ones_like(t)/R0,'k:')
pl.plot(t, np.ones_like(t)*(1-(1+np.log(R0))/R0),'k:')

i = np.argmax(I)
pl.plot(t[[i,i]],[0,1],'k:')

pl.show()


