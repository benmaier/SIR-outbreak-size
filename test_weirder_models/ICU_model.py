import numpy as np
import epipack as epk
import matplotlib.pyplot as pl
from bfmplot.sequences import bochenska2 as colors

from scipy.stats import gamma


n = 30
q1 = 1
q2 = 9

default_rate = 1.

R0 = 3
e0 = 1e-8
p_ICU= 0.05

def get_two_spike_model(target_R0=None,include_ICU_modeling=False,ICU_prob=p_ICU,R0_prefactor=1.0):

    if include_ICU_modeling and target_R0 is not None:
        pure_model = get_two_spike_model(ICU_prob=0.0)
        pure_model.set_initial_conditions({'S':1})
        R0_init = pure_model.get_next_generation_matrix_leading_eigenvalue()
        R0_prefactor = target_R0 / R0_init


    compartments = ['S','R'] + [
                        f'E{i}' for i in range(n)
                    ] + ['A'] + [
                        f'W{i}' for i in range(n)
                    ] + ['I']

    if include_ICU_modeling:
        compartments += [
                        f'U{i}' for i in range(n)
                    ]
    else:
        ICU_prob = 0.0

    model = epk.MatrixEpiModel(compartments)



    transition_processes = [
            (f'E{n-1}', default_rate, 'A'),
            ('A', default_rate, 'W0'),
            (f'W{n-1}', default_rate, 'I'),
            ('I', default_rate*(1-ICU_prob), 'R'),
        ] + [
                (f'E{i}', default_rate, f'E{i+1}') for i in range(n-1)
        ] + [
                (f'W{i}', default_rate, f'W{i+1}') for i in range(n-1)
    ]

    if include_ICU_modeling:
        transition_processes += [
            ('I', default_rate*ICU_prob, 'U0'),
            (f'U{n-1}', default_rate, 'R'),
        ] + [
            (f'U{i}', default_rate, f'U{i+1}') for i in range(n-1)
        ]

    model.add_transition_processes(transition_processes)

    model.add_transmission_processes([
            ('S', 'A', R0_prefactor*q1*default_rate, 'E0', 'A'),
            ('S', 'I', R0_prefactor*q2*default_rate, 'E0', 'I'),
        ])

    if target_R0 is not None:
        model.set_R0(target_R0, {'S':1})

    return model


def exploration():
    ICUmodel = get_two_spike_model(target_R0=R0,include_ICU_modeling=True)
    model = get_two_spike_model(target_R0=R0)


    #t = np.linspace(0,(n)*4/default_rate,101)
    model.set_initial_conditions({'S':1})
    rate = model.get_jacobian_leading_eigenvalue(returntype='real')
    t = np.linspace(0,n*4/default_rate,101)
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
    ICUmodel.set_initial_conditions({'S':1-e0, 'E0': e0})



    tmax = (-np.log(e0/2))/(R0**(1/shape) - 1) * Tg / shape
    print(-np.log(e0/2)/(tmax), rate)
    t = np.linspace(0,tmax*2,1001)
    res = ICUmodel.integrate(t)

    Imax = 1-1/R0-np.log(R0)/R0
    Jmax = TP/Tg * Imax
    Umax = p_ICU * (((n+1)*2+n)/default_rate-TP) / Tg * Imax


    J = sum([res[k] for k in res if k != 'S' and k!= 'R' and k[0] != 'U' ])
    U = sum([res[k] for k in res if k[0] == 'U' ])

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

    pl.plot(t, J)
    pl.plot(t, U)
    pl.plot(t[[0,-1]], [Umax]*2, 'k:')
    pl.plot(t[[0,-1]], [Jmax]*2, 'k:')


    pl.show()

def scan_R0_ICU(R0s):

    Jmaxs = np.zeros_like(R0s)
    Umaxs = np.zeros_like(R0s)
    simJmaxs = np.zeros_like(R0s)
    simUmaxs = np.zeros_like(R0s)

    R0 = 3
    model = get_two_spike_model(target_R0=R0)

    model.set_initial_conditions({'S':1})

    #t = np.linspace(0,-np.log(e0/2)/rate,101)
    #K = model.get_infection_kernel(t)
    #p, P = model.get_sojourn_pdf_and_ccdf(t)
    #TP = model.get_mean_sojourn_time()
    Tg = model.get_mean_generation_time()
    #T2 = np.trapz(K*t*t/R0, x=t)
    #Tvar = T2 - Tg**2
    #assert(np.isclose(TP, (n+1)*2))
    #scale = Tvar / Tg
    #shape = Tg / scale

    for i, R0 in enumerate(R0s):
        ICUmodel = get_two_spike_model(target_R0=R0,include_ICU_modeling=True)
        #model = get_two_spike_model(target_R0=R0)


        #model.set_initial_conditions({'S':1})
        #Tg = model.get_mean_generation_time()
        #TP = model.get_mean_sojourn_time()


        #model.set_initial_conditions({'S':1-e0, 'E0': e0})
        ICUmodel.set_initial_conditions({'S':1-e0, 'E0': e0})
        rate = ICUmodel.get_jacobian_leading_eigenvalue(returntype='real')



        tmax = (-np.log(e0/2))/rate
        #print(-np.log(e0/2)/(tmax), rate)
        t = np.linspace(0,tmax*2,1001)
        res = ICUmodel.integrate(t)



        J = sum([res[k] for k in res if k != 'S' and k!= 'R' and k[0] != 'U' ])
        U = sum([res[k] for k in res if k[0] == 'U' ])

        simJmax = np.max(J)
        simUmax = np.max(U)

        simJmaxs[i] = simJmax
        simUmaxs[i] = simUmax


    return Jmaxs, Umaxs, simJmaxs, simUmaxs, Tg


def analyze_R0_ICU_peak(R0s):


    Jmaxs, Umaxs, simJmaxs, simUmaxs, Tg = scan_R0_ICU(R0s)

    R0s_lin = np.linspace(R0s[0], R0s[-1], 101)

    Imax = 1-1/R0s_lin-np.log(R0s_lin)/R0s_lin
    Umax = p_ICU * (n/default_rate) / Tg * Imax

    pl.figure()
    pl.plot(R0s, simUmaxs, 'o',label='simulation')
    pl.plot(R0s_lin, Umax,'-',label=r'$(T_{out}-T_{in})\left(1-\frac{1}{R_0}-\frac{\log R_0}{R_0}\right)/T_g$')
    pl.xlabel('R0')
    pl.ylabel('Peak ICU prevalence')
    pl.legend()


    pl.gcf().tight_layout()


if __name__=="__main__":
    R0s = np.linspace(1,10,21) + 0.1
    analyze_R0_ICU_peak(R0s)
    #exploration()
    pl.show()
