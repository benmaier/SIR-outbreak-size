import numpy as np
import epipack as epk
import matplotlib.pyplot as pl

_E0 = 1e-6

def measure_max_prevalences(R0, relative_latent_rate, Tg=1, e0=_E0):

    #Tg = 1/omega + 1/gamma
    #   = 1/(r gamma) + 1/gamma
    # 1/gamma = Tg / (1+1/r)
    # gamma = (1+1/r) / Tg

    # R0 = alpha / gamma
    # alpha = R0 gamma

    r = relative_latent_rate

    recovery_rate = (1+1/r) / Tg
    infection_rate = R0*recovery_rate

    growth_rate = recovery_rate/2 * (np.sqrt((r+1)**2+4*r*(R0-1)) - (r+1))
    tpeak = -np.log(e0/2) / growth_rate
    t = np.linspace(0,2*tpeak, 1001)

    symptomatic_rate = recovery_rate * relative_latent_rate
    mdl = epk.SEIRModel(infection_rate, recovery_rate, symptomatic_rate)
    mdl.set_initial_conditions({'S':1-e0, 'E': e0})

    res = mdl.integrate(t)
    E = res['E']
    I = res['I']
    J = E + I

    Emax = np.max(E)
    Imax = np.max(I)
    Jmax = np.max(J)

    SIR_Imax = (1-1/R0-np.log(R0/(1-e0))/R0)

    return {
            'Emax' : Emax,
            'Imax' : Imax,
            'Jmax' : Jmax,
            'Tg' : Tg,
            'Tp' : Tg,
            'SIR_Imax': SIR_Imax,
            'T_removal' : 1/recovery_rate,
            'T_latent': 1/(r*recovery_rate),
        }

def theory_max_prevalences(R0s, relative_latent_rate, Tg=1, e0=_E0):

    SIR_Imax = (1-1/R0s-np.log(R0s/(1-e0))/R0s)
    r = relative_latent_rate

    gamma = (1+1/r) / Tg
    omega = r*gamma
    T_removal = 1/gamma
    T_latent = 1/omega
    Tp = Tg

    Jmax = SIR_Imax * Tp/Tg
    Imax = SIR_Imax * (Tp-T_latent)/Tg
    Emax = SIR_Imax * (T_latent)/Tg

    return Emax, Imax, Jmax


def scan_max_prevalences():

    R0s = np.linspace(1,5,20)+.1
    R0s_th = np.linspace(1,5,101)+.1

    relative_latent_rates = [0.1,0.5,1.0,2.0,10]

    fig, ax = pl.subplots(1, 3, figsize=(10,4),constrained_layout=True)

    for ir, r in enumerate(relative_latent_rates):
        Eth, Ith, Jth = theory_max_prevalences(R0s_th, r)
        Emaxs = []
        Imaxs = []
        Jmaxs = []
        for iR0, R0 in enumerate(R0s):
            res = measure_max_prevalences(R0, r)
            Emaxs.append(res['Emax'])
            Imaxs.append(res['Imax'])
            Jmaxs.append(res['Jmax'])

        ax[0].plot(R0s_th, Eth, '-k')
        ax[0].plot(R0s, Emaxs, 'o', label=f'{r=:.1f}')
        ax[1].plot(R0s_th, Ith, '-k')
        ax[1].plot(R0s, Imaxs, 's', label=f'{r=:.1f}')
        ax[2].plot(R0s_th, Jth, '-k')
        ax[2].plot(R0s, Jmaxs, 'd', label=f'{r=:.1f}')

    ax[0].legend()

    ax[0].set_ylabel('E')
    ax[1].set_ylabel('I')
    ax[2].set_ylabel('J')

    for a in ax:
        a.set_xlabel('R0')

    pl.show()

if __name__=="__main__":
    scan_max_prevalences()
