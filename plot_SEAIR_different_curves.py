import numpy as np

import json
import matplotlib.pyplot as pl

from contact_matrices import countries

from  SEAIR_age_structured import plot_country_reduction, imax_theory, _i0, plot_country_inflection_time_increase, markers, colors, inflection_time_theory_2021, homog_model_find_inflection_point
from theory import find_inflection_t_and_r_from_new_approx, find_time_of_inflection_KM, find_time_of_inflection_exact


import pickle
from rich import print

with open('result_data/full_curves_for_countries_initialize_in_E.pickle','rb') as f:
    results = pickle.load(f)
    R0s = results['R0']

rateE = 1
rateA = 1
rateI = 1/2

def collapse_curves_and_find_max(res,N):
    _I = filter(lambda x: x.startswith('I'), res)
    _A = filter(lambda x: x.startswith('A'), res)
    _E = filter(lambda x: x.startswith('E'), res)
    I = sum(res[x]/N for x in _I)
    A = sum(res[x]/N for x in _A)
    E = sum(res[x]/N for x in _E)
    incI = A/rateA
    Amax = np.max(A)
    incImax = np.max(incI)
    Imax = np.max(I)
    Emax = np.max(E)
    J = E + A + I
    Jmax = np.max(J)

    return Emax, Amax, Imax, incImax, Jmax


fig, ax = pl.subplots(1,4,figsize=(10,4),sharex=True)


for i, country in enumerate(countries.codes):
    res = next(filter(lambda x: x['countrycode'] == country, results['results']))
    curves_by_R0 = res['curves_by_R0']
    N = res['N']

    Emaxs = []
    Amaxs = []
    Imaxs = []
    Jmaxs = []
    incImaxs = []
    for iR0, (R0, curves) in enumerate(zip(R0s, curves_by_R0)):
        Emax, Amax, Imax, incImax, Jmax = collapse_curves_and_find_max(curves['res'], N)
        Emaxs.append(Emax)
        Imaxs.append(Imax)
        Amaxs.append(Amax)
        Jmaxs.append(Jmax)
        incImaxs.append(incImax)



    ax[0].plot(R0s, Emaxs,'s')
    ax[1].plot(R0s, incImaxs,'s')
    ax[2].plot(R0s, Imaxs,'s')
    ax[3].plot(R0s, Jmaxs,'s')


R0 = np.linspace(R0s[0],R0s[-1],1001)

SIR_prev_max = 1 - 1/R0 - np.log(R0) / R0
Tg = 3.6

ax[0].plot(R0,SIR_prev_max/Tg/rateE)
ax[1].plot(R0,SIR_prev_max/Tg/rateA)
ax[2].plot(R0,SIR_prev_max/Tg/rateI)
ax[3].plot(R0,SIR_prev_max/Tg*(1/rateE+1/rateA+1/rateI))
ax[3].plot(R0,SIR_prev_max)

ax[0].set_xlim(1,5)

fig.tight_layout()

pl.show()


