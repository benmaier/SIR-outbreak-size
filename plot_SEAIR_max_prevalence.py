import numpy as np

import json
import matplotlib.pyplot as pl

from contact_matrices import countries

from  SEAIR_age_structured import plot_country_reduction, imax_theory, _i0, plot_country_inflection_time_increase, markers, colors, inflection_time_theory_2021, homog_model_find_inflection_point, get_model
from theory import find_inflection_t_and_r_from_new_approx, find_time_of_inflection_KM, find_time_of_inflection_exact

s0 = 1-_i0
generation_time = 3.6

model = get_model(10,i00=0,CI=np.array([[1.]]),CA=np.array([[1.]]),Ns=[1.])

shape, scale = model.get_generation_time_distribution_gamma_fit_shape_and_scale(np.linspace(0,10,1001))
print(shape, scale)



with open('result_data/max_prevalence_for_countries_initialize_in_eigenvector.json', 'r') as f:
    data = json.load(f)
    R0s = np.array(data['R0'])

    tstar = np.array([find_inflection_t_and_r_from_new_approx(s0, R0)[0] for R0 in R0s])
    tstar_KM = np.array([find_time_of_inflection_KM(R0,s0=s0)for R0 in R0s])
    t_ex = np.array([find_time_of_inflection_exact(R0, s0=s0) for R0 in R0s])
    t_ex_SEAIR = np.array([homog_model_find_inflection_point(R0, s0=s0) for R0 in R0s])



fig, axs = pl.subplots(3,3,figsize=(7,7))
ax = axs.flatten()
fig2, axs2 = pl.subplots(3,3,figsize=(7,7))
ax2 = axs2.flatten()
fig3, axs3 = pl.subplots(3,3,figsize=(7,7))
ax3 = axs3.flatten()

cfig, imax_ax = pl.subplots(1,1,figsize=(4,4))
tmax_ax = imax_ax.inset_axes([0.5,0.15,0.5,0.35])
caxs = [imax_ax, tmax_ax]


for i, country in enumerate(countries.codes):
    res = next(filter(lambda x: x['countrycode'] == country, data['results']))

    ax[i].plot(R0s-1, res['Imax'])
    ax[i].plot(R0s-1, imax_theory(R0s))
    #ax[i].plot(R0s-1, 1-1/R0s-(np.sqrt(R0s)-1/np.sqrt(R0s))/R0s)
    ax[i].set_xscale('log')
    ax[i].set_yscale('log')

    ax2[i].plot(R0s[::3], res['Imax'][::3],'s')
    ax2[i].plot(R0s, imax_theory(R0s))
    #ax2[i].plot(R0s, 1-1/R0s)
    ax2[i].set_ylim(0,1)

    ax3[i].plot(R0s-1, res['tmax'],label='sim')
    ax3[i].plot(R0s-1, tstar*generation_time,label='new approx')
    ax3[i].plot(R0s-1, t_ex*generation_time,label='exact')
    ax3[i].plot(R0s-1, t_ex_SEAIR,label='exact SEAIR')
    ax3[i].set_yscale('log')
    ax3[i].set_xscale('log')
    ax3[i].plot(R0s-1,(-np.log(_i0)*(1+np.log(R0s)/2))/(R0s-1)*generation_time,label=r'-$\log j_0\log(R_0+1)/(R_0-1)$')
    ax3[i].plot(R0s-1,(np.log(2)-np.log(_i0)+2*np.log(1-1/R0s))/(R0s-1)*generation_time,label=r'-$\log j_0/(R_0-1)$')
    ax3[i].plot(R0s-1,tstar_KM*generation_time,label='KM')
    ax3[i].plot(R0s-1,inflection_time_theory_2021(R0s)*generation_time,':',c='k',label=r'2021')


    caxs[0].plot(R0s[::3], res['Imax'][::3],markers[i],ls='None',alpha=0.3,color=colors[3])
    caxs[1].plot(R0s-1, res['tmax'],markers[i],ls='None',alpha=0.3,color=colors[3])
    caxs[0].set_ylabel('max total prevalence')
    caxs[1].set_ylabel('time of peak (d)')
    caxs[0].set_xlabel('R0')
    caxs[1].set_xlabel('R0')
    if i == len(countries.codes)-1:
        caxs[0].plot(R0s, imax_theory(R0s),c='k',label=r'$1-1/R_0-\log(R_0)/R_0$')
        #caxs[1].plot(R0s-1,(-np.log(_i0))/(R0s-1)*generation_time,c='k',label=r'-$\log j_0/(R_0-1)$')
        #caxs[1].plot(R0s-1,(-np.log(_i0)*(1+np.log(R0s)))/(R0s-1)*generation_time,'--',c='k',label=r'-$\log j_0\log(R_0+1)/(R_0-1)$')
        #caxs[1].plot(R0s-1,(-np.log(_i0)*np.sqrt((1+R0s)/2))/(R0s-1)*generation_time,':',c='k',label=r'-$\log j_0\sqrt{(R_0+1)/2}/(R_0-1)$')
        caxs[1].plot(R0s-1,-np.log(_i0)/(R0s**(1/shape)-1)*scale,':',c='k',label=r'-$\log (j_0)\theta/({R_0}^{1/\alpha}-1)$')
        #caxs[1].plot(R0s-1,(-np.log(_i0))/(R0s-1)*generation_time,':',c='k',label=r'-$\log j_0(R_0+1)/(R_0-1)/2$')
        #caxs[1].plot(R0s-1,inflection_time_theory_2021(R0s)*generation_time,':',c='k',label=r'2021')
    #caxs[1].plot(R0s-1,(-np.log(_i0))/(R0s-1)*generation_time,label=r'-$\ln j_0/(R_0-1)$')
    #caxs[1].plot(R0s-1,tstar_KM*generation_time,label='KM')
    #ax2[i].plot(R0s, imax_theory(R0s))
    #ax2[i].plot(R0s, 1-1/R0s)
    #ax2[i].set_ylim(0,1)

ax3[0].legend()

caxs[1].set_xscale('log')
caxs[1].set_yscale('log')
caxs[1].set_xticks([0.1,1,10])
caxs[1].set_xticklabels([1.1,2,11])
caxs[0].legend()
caxs[1].legend()

fig.tight_layout()

plot_country_reduction('Imax')
plot_country_inflection_time_increase(scale,shape)



pl.show()

