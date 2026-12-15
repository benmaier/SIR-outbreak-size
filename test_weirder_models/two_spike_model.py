import numpy as np
import epipack as epk
import matplotlib.pyplot as pl
from bfmplot.sequences import bochenska2 as colors

from scipy.stats import gamma

n = 30
q1 = 10
q2 = 10

default_rate = 1.

R0 = 3
e0 = 1e-8

compartments = ['S','R'] + [
                    f'E{i}' for i in range(n)
                ] + ['A'] + [
                    f'W{i}' for i in range(n)
                ] + ['I']

model = epk.MatrixEpiModel(compartments)

model.add_transition_processes([
        (f'E{n-1}', default_rate, 'A'),
        ('A', default_rate, 'W0'),
        (f'W{n-1}', default_rate, 'I'),
        ('I', default_rate, 'R'),
    ] + [
            (f'E{i}', default_rate, f'E{i+1}') for i in range(n-1)
    ] + [
            (f'W{i}', default_rate, f'W{i+1}') for i in range(n-1)
    ])

model.add_transmission_processes([
        ('S', 'A', q1*default_rate, 'E0', 'A'),
        ('S', 'I', q2*default_rate, 'E0', 'I'),
    ])
model.set_initial_conditions({'S':1})
R0_init = model.get_next_generation_matrix_leading_eigenvalue()

model.set_R0(R0, {'S':1})



#print(model.quadratic_rates)
#for C, M in zip(model.compartments, model.quadratic_rates):
#    if np.any(M.toarray().flatten()!=0):
#        print(C)
#        print(M.toarray())

#print(model.get_next_generation_matrix_leading_eigenvalue())

t = np.linspace(0,(n)*4/default_rate,101)
model.set_initial_conditions({'S':1})
rate = model.get_jacobian_leading_eigenvalue(returntype='real')
K = model.get_infection_kernel(t)
p, P = model.get_sojourn_pdf_and_ccdf(t)
TP = model.get_mean_sojourn_time()
Tg = model.get_mean_generation_time()
print(f"{Tg=:.2f}")
print(f"{TP=:.2f}, num. test: {t[:-1].dot(p[:-1]*np.diff(t))}")
T2 = np.trapz(K*t*t/R0, x=t)
Tvar = T2 - Tg**2
print(f"{T2=:.2f}")

# fit to gamma
#var = shape * scale**2
#mean = shape * scale
#scale = var / mean
#shape = mean / scale
scale = Tvar / Tg
shape = Tg / scale

print(f"{scale=}", f"{shape=}")

gam = gamma(scale=scale,a=shape)
pl.plot(t, K, label='infection kernel')
pl.plot(t, gam.pdf(t)*R0, label='Gamma dist approx.')
pl.plot(t, P, '--', label='sojourn time ccdf')
pl.plot(t, p, '--', label='sojourn time pdf')
pl.xlabel('time')
pl.ylabel('reproduction density')
pl.legend()
pl.tight_layout()


model.set_initial_conditions({'S':1-e0, 'E0': e0})



tmax = (-np.log(e0/2))/(R0**(1/shape) - 1) * Tg / shape
print(-np.log(e0/2)/(tmax), rate)
t = np.linspace(0,tmax*2,1001)
res = model.integrate(t)


J = sum([res[k] for k in res if k != 'S' and k!= 'R' ])

pl.figure()
pl.plot(t, res['S'])
pl.plot(t, J)
pl.plot(t, res['R'])

pl.plot([tmax]*2,pl.gca().get_ylim(),':k')

SIR = epk.SIRModel(R0/Tg,1/Tg)
SIR.set_initial_conditions({'S':1-e0, 'I': e0})

tmaxSIR = -np.log(e0/2)/(R0 - 1) * Tg
resSIR = SIR.integrate(t)
scltime = tmaxSIR/tmax
scltime = 1
pl.plot([tmaxSIR]*2,pl.gca().get_ylim(),':k')
pl.plot(t/scltime, resSIR['S'])
pl.plot(t/scltime, resSIR['I'])
pl.plot(t/scltime, resSIR['R'])
pl.plot()


pl.figure()

incSIR = R0/Tg * resSIR['S']*resSIR['I']
inc = R0 * res['S'] * (q1*res['A'] + q2*res['I']) * default_rate / R0_init



pl.plot(t, incSIR,label='SIR')
pl.plot(t, inc,label='two peaks')
pl.xlabel('time')
pl.ylabel('incidence')
pl.legend()

pl.figure()
pl.plot(resSIR['S'], incSIR,label='SIR')
pl.plot(res['S'], inc,label='two peaks')
pl.xlabel('S')
pl.ylabel('-dS/dt (incidence)')
pl.legend()

pl.plot([1/R0]*2,pl.gca().get_ylim())

pl.figure()
pl.plot([1/R0]*2,pl.gca().get_ylim())
pl.plot(resSIR['S'], resSIR['I'],label='SIR')
pl.plot(res['S'], J,label='two peaks')

Imax = 1-1/R0 - np.log(R0)/R0

pl.plot([0,1],[Imax]*2,':')
pl.plot([0,1],[Imax*TP/Tg]*2,':')
pl.legend()
pl.xlabel('S')
pl.ylabel('prevalence')

pl.figure()
off = 200
pl.plot(resSIR['S'][off:-off-1], -np.diff(incSIR[off:-off])/np.diff(resSIR['S'][off:-off]),label='SIR')
pl.plot(res['S'][off:-off-1], -np.diff(inc[off:-off])/np.diff(res['S'][off:-off]),label='two-peaks')
pl.xlabel('S')
pl.ylabel('instantaneous rate r(S)')
pl.legend()
pl.plot([1/R0]*2,pl.gca().get_ylim())

pl.figure()
pl.plot(resSIR['S'][off:-off-1], np.diff(incSIR[off:-off])/np.diff(t[off:-off])/incSIR[off:-off-1],label='SIR')
pl.plot(res['S'][off:-off-1], np.diff(inc[off:-off])/np.diff(t[off:-off])/inc[off:-off-1],label='two-peaks')
pl.xlabel('S')
pl.ylabel('instantaneous rate r(S)')
pl.legend()
pl.plot([1/R0]*2,pl.gca().get_ylim())


pl.figure()
pl.plot(resSIR['S'][off:-off-1], np.diff(resSIR['I'][off:-off])/np.diff(t[off:-off])/resSIR['I'][off:-off-1],label='SIR')
pl.plot(res['S'][off:-off-1], np.diff(J[off:-off])/np.diff(t[off:-off])/J[off:-off-1],label='two-peaks')

pl.xlabel('S')
pl.ylabel('instantaneous prevalence rate r(S)')
pl.plot([1/R0]*2,pl.gca().get_ylim())
pl.legend()

pl.figure()
o = 10
FOI_SIR = incSIR/resSIR['S']
FOI = inc / res['S']
pl.plot(resSIR['S'][o:-o], FOI_SIR[o:-o],label='SIR')
pl.plot(res['S'][o:-o], FOI[o:-o],label='two-peaks')
pl.plot(resSIR['S'][o:-o], FOI_SIR[o:-o]*Tg/R0,label='SIR')
pl.plot(res['S'][o:-o], FOI[o:-o]*Tg/R0,label='two-peaks')
pl.plot([1/R0]*2,pl.gca().get_ylim())

pl.xlabel('S')
pl.ylabel('force of infection $\Lambda$')
pl.gcf().tight_layout()

pl.figure(figsize=(8,6))

incSIR2 = -np.diff(resSIR['S'])/np.diff(t)
inc2 = -np.diff(res['S'])/np.diff(t)
tx = t[[0,-1]]


pl.plot(t, resSIR['I'],c=colors[0],label='prev')
pl.plot(t, J,c=colors[0])
pl.plot(t, resSIR['S'],c=colors[1],label='S')
pl.plot(t, res['S'],c=colors[1])
pl.plot(t, incSIR,c=colors[2],label='inc')
pl.plot(t, inc, c=colors[2])
pl.plot(t[1:], incSIR2,c='k',zorder=-1000,lw=2,alpha=0.3,label='inc2')
pl.plot(t[1:], inc2, c='k',zorder=-1000,lw=2,alpha=0.3)
pl.plot(t, FOI_SIR,c=colors[3],label='FOI')
pl.plot(t, FOI, c=colors[3])
pl.plot(tx,[1/R0]*2,':k')
pl.plot(tx,[Imax/Tg]*2,':',color='grey')
pl.yscale('log')
pl.ylim(1e-3,1)
ndxSIR = np.argmin(np.abs(resSIR['S'] - 1/R0))
ndx = np.argmin(np.abs(res['S'] - 1/R0))
pl.plot([t[ndx]]*2,pl.ylim(),':k')
pl.plot([t[ndxSIR]]*2,pl.ylim(),':k')
pl.plot([t[ndx]-Tg/2]*2,pl.ylim(),'--k')
pl.plot([t[ndxSIR]-Tg/2]*2,pl.ylim(),'--k')
pl.legend()







pl.show()

