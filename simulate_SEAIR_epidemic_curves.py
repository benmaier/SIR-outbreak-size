import numpy as np
from SEAIR_age_structured import get_epidemic_curves, load_contact_data, countries, make_max_prev_analysis_for_all_countries, _i0, get_homog_model_epidemic_curves, make_full_curve_analysis_for_all_countries
import matplotlib.pyplot as pl
from tqdm import tqdm
import matplotlib.ticker as mtick
import epipack as epk

generation_time = Tg = 3.6

def test():
    R0s = [1.1, 2.0, 5.0, 10.0]

    for country in tqdm(countries.codes[:1]):
        fig, ax = pl.subplots(1,4,figsize=(10,4))
        fig2, ax2 = pl.subplots(2,4,figsize=(20,10),sharey=True)
        for i, R0 in enumerate(R0s):

            a = ax[i]
            C, N = load_contact_data(country)
            Ntot = N.sum()
            for j,init in enumerate(['I','eigenvector']):
                t, S, E, A, I, R, J, res, Ns = get_epidemic_curves(R0, CI=C, CA=C*0.5, Ns=N,initialize_in=init,
                                                 return_full_result=True)
                a.plot(t, S)
                a.plot(t, J)
                a.plot(t, R)
                for k, v in res.items():
                    ax2[j,i].plot(t, v, label=k)
                ax2[j,i].set_yscale('log')
                ax2[j,i].plot(t, I, lw=3,c='k')
            a.yaxis.set_major_formatter(mtick.PercentFormatter(1))
            t, res = get_homog_model_epidemic_curves(R0, s0=1-_i0)
            xSEAIR = -np.log(_i0) * Tg / (R0-1) * np.log(1+R0)
            x = -np.log(_i0) * Tg / (R0-1)
            SIR = epk.SIRModel(R0/Tg, 1/Tg)\
                       .set_initial_conditions({'S':(1-_i0), 'I': _i0})
            tSIR = np.linspace(0,2*xSEAIR,101)
            SIRres = SIR.integrate(tSIR)
            for j in range(2):
                ax2[j,i].plot([xSEAIR]*2,ax2[j,i].get_ylim())
                ax2[j,i].plot([x,x],ax2[j,i].get_ylim())
                ax2[j,i].plot(t, res['I0']+res['A0']+res['E0'],c='r')
                ax2[j,i].plot(tSIR, SIRres['I'],':',c='b')
                ax2[j,i].plot(tSIR[:50], _i0*np.exp((R0-1)/Tg*tSIR[:50]),':',c='b')

        fig.tight_layout()
        fig.suptitle(country)
        fig2.tight_layout()

    pl.show()

if __name__ == "__main__":
    #make_max_prev_analysis_for_all_countries(initialize_in='eigenvector')
    #test()
    from rich import print
    print(make_full_curve_analysis_for_all_countries(initialize_in='E'))
