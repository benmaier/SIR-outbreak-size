import numpy as np
import epipack as epk

from tqdm import tqdm


from scipy.optimize import newton

import matplotlib.pyplot as pl

from paper_style import COLORS as colors

from matplotlib.ticker import PercentFormatter


def _check_parameters(R0, s0):
    """The closed-form time courses need an outbreak (R0 s0 > 1) and a finite
    seed. For 1 - s0 below about 1e-8 the root of the polynomial next to 1 is
    not resolved in double precision and the times lose accuracy."""
    if not R0*s0 > 1:
        raise ValueError(f"no outbreak for R0*s0 = {R0*s0} <= 1")
    if not s0 < 1:
        raise ValueError("s0 has to be smaller than 1 (the outbreak needs a seed)")

def _no_pade_setup(R0, s0):
    """Roots u_k of q(u) = -R0 s0 u^3 + u^2 + R0 u - 1 and partial-fraction
    weights B_k of (1+u^2)/(u q(u)) = -1/u + sum_k B_k/(u-u_k)."""
    q = np.poly1d([-R0*s0, 1., R0, -1.])
    uk = q.roots.astype(complex)
    B = (1 + uk**2) / (uk * q.deriv()(uk))
    return uk, B

def t_of_u(u, R0, s0):
    """Closed-form time for the m=2 logarithm approximation (no Pade step),
    as function of u = sqrt(s/s0)."""
    uk, B = _no_pade_setup(R0, s0)
    u = np.atleast_1d(u).astype(complex)
    t = np.log(u) + np.sum(B[None,:]*np.log((1-uk[None,:])/(u[:,None]-uk[None,:])),axis=1)
    return t.real

def r_of_u(u, R0):
    return (1/u - u)/R0

def u_of_r(r, R0):
    return (-R0*r + np.sqrt((R0*r)**2 + 4))/2

def final_u(R0, s0):
    """Root of q closest to 1/R0, where the approximate epidemic ends."""
    _check_parameters(R0, s0)
    uk, _ = _no_pade_setup(R0, s0)
    uk = uk[np.abs(uk.imag) < 1e-9].real
    return uk[(uk > 0) & (uk < 1)].max()

def new_approx(R0, s0, n_r_samples=10001, rel_end=1-1e-3):
    """Parametric closed-form solution t, r for m=2 without Pade step."""
    r_final = r_of_u(final_u(R0, s0), R0)
    rs = np.logspace(-6, np.log10(rel_end*r_final), n_r_samples)
    ts = t_of_u(u_of_r(rs, R0), R0, s0)
    return np.concatenate(([0.], ts)), np.concatenate(([0.], rs))

def find_inflection_t_and_r_no_pade(s0, R0):
    """Time of peak prevalence: positive root of 2 R0 s0 u^3 - u^2 - 1 = 0."""
    _check_parameters(R0, s0)
    roots = np.roots([2*R0*s0, -1., 0., -1.])
    u_star = roots[np.abs(roots.imag) < 1e-10].real.max()
    return t_of_u(u_star, R0, s0)[0], r_of_u(u_star, R0)

def _power_mean_setup(R0, s0):
    """Roots v_k of Q(v) = R0 (1+v)^3 (1 - s0 v^3) - 8 (1 - v^3) and weights C_k
    for the time-domain solution based on the power mean with exponent 1/3."""
    R0, s0 = float(R0), float(s0)
    Q = np.poly1d([R0])*np.poly1d([1., 1.])**3*np.poly1d([-s0, 0., 0., 1.]) - np.poly1d([-8., 0., 0., 8.])
    vk = Q.roots.astype(complex)
    C = 24*(1 + vk**2) / ((1 + vk)*Q.deriv()(vk))
    return vk, C

def t_of_v(v, R0, s0):
    """Closed-form time as function of v = (s/s0)^(1/3), power mean 1/3."""
    vk, C = _power_mean_setup(R0, s0)
    v = np.atleast_1d(v).astype(complex)
    t = -3*np.log(2/(1+v)) + np.sum(C[None,:]*(np.log(1-vk[None,:]) - np.log(v[:,None]-vk[None,:])),axis=1)
    return t.real

def r_of_v(v, R0):
    return 8*(1-v**3)/(R0*(1+v)**3)

def final_v(R0, s0):
    """Real root of Q below 1 where the approximate epidemic ends (negative for R0 > 8)."""
    _check_parameters(R0, s0)
    vk, _ = _power_mean_setup(R0, s0)
    real = vk[np.abs(vk.imag) < 1e-9].real
    return real[real < 1-1e-9].max()

def new_approx_power_mean(R0, s0, n_samples=10001, rel_end=1-1e-3, t_tail=10.):
    """Parametric closed-form solution t, r based on the power mean 1/3.
    For R0 > 8 the susceptibles are depleted at finite time and r relaxes
    exponentially afterwards."""
    vf = final_v(R0, s0)
    if vf > 1e-9:
        vs = vf + (1-vf)*(1 - np.logspace(-7, np.log10(rel_end), n_samples))
        ts = t_of_v(vs, R0, s0)
        rs = r_of_v(vs, R0)
    elif vf > -1e-9:
        # R0 = 8: the susceptibles are depleted only for t -> infinity
        vs = 1 - np.logspace(-7, np.log10(rel_end), n_samples)
        ts = t_of_v(vs, R0, s0)
        rs = r_of_v(vs, R0)
    else:
        vs = 1 - np.logspace(-7, 0, n_samples)
        ts = t_of_v(vs, R0, s0)
        rs = r_of_v(vs, R0)
        dt = np.linspace(0, t_tail, 1001)[1:]
        ts = np.concatenate((ts, ts[-1] + dt))
        rs = np.concatenate((rs, 1-(1-8/R0)*np.exp(-dt)))
    return np.concatenate(([0.], ts)), np.concatenate(([0.], rs))

def find_inflection_t_and_r_power_mean(s0, R0):
    """Time of peak prevalence: root in (0,1) of R0 s0 v^2 (1+v)^4 = 8 (1+v^2)."""
    _check_parameters(R0, s0)
    roots = (np.poly1d([float(R0*s0), 0., 0.])*np.poly1d([1., 1.])**4 - np.poly1d([8., 0., 8.])).roots
    roots = roots[(np.abs(roots.imag) < 1e-10) & (roots.real > 0) & (roots.real < 1)].real
    v_star = roots.max()
    return t_of_v(v_star, R0, s0)[0], r_of_v(v_star, R0)

def find_time_of_inflection_exact_precise(R0, s0):
    from scipy.integrate import solve_ivp
    f = lambda t, y: [-R0*y[0]*y[1], y[1]*(R0*y[0]-1)]
    ev = lambda t, y: R0*y[0]-1
    ev.terminal = True
    return solve_ivp(f, [0, 1e6], [s0, 1-s0], events=ev, rtol=1e-11, atol=1e-20).t_events[0][0]


def find_inflection_t_and_r_from_new_approx(s0, R):

    # Define the polynomial coefficients
    poly_coeffs = [
              R**4 * s0,           # x^4 term
         -6 * R**3 * s0 + 2*R**2,  # x^3 term
         18 * R**2 * s0 - 2*R**2,  # x^2 term
        -32 * R * s0 + 32,         # x term
        -32 + 32*s0,               # constant
    ]

    roots = np.roots(poly_coeffs)

    sum_g2 = lambda r: np.real(np.sum(
            ((16 + (R*roots)**2) / (roots-r)**2) \
                    / \
               (16 - 16 * R * s0 - 2 * R**2 * roots + 18 * R**2 * s0 * roots \
                +3 * R**2 * roots**2 - 9 * R**3 * s0 * roots**2 + 2 * R**4 * s0 * roots**3)
          ))
    sum_g3 = lambda r: np.real(np.sum(
            2*((16 + (R*roots)**2) /(roots-r)**3) \
                    / \
               (16 - 16 * R * s0 - 2 * R**2 * roots + 18 * R**2 * s0 * roots \
                +3 * R**2 * roots**2 - 9 * R**3 * s0 * roots**2 + 2 * R**4 * s0 * roots**3)
        ))

    r_star = newton(sum_g2, x0=0, fprime=sum_g3)

    sum_g = np.real(np.sum(
            ((16 + (R*roots)**2) * np.log(roots/(roots-r_star))) \
                    / \
               (16 - 16 * R * s0 - 2 * R**2 * roots + 18 * R**2 * s0 * roots \
                +3 * R**2 * roots**2 - 9 * R**3 * s0 * roots**2 + 2 * R**4 * s0 * roots**3)
          ))


    return sum_g, r_star

def sigmoid_approx(t, R0, s0):
    fac = 1/R0**2/s0
    A = R0*s0 - 1
    B = np.sqrt((R0*s0-1)**2+2*s0*(1-s0)*R0**2)
    return fac * (A + B*np.tanh(0.5*B*t - np.arctanh(A/B)))

def model_exact_integrated(t, R0, s0, return_whole_result=False):
    model = epk.SIRModel(R0, recovery_rate=1)\
               .set_initial_conditions({'S':s0, 'I': 1-s0})
    res = model.integrate(t)
    if return_whole_result:
        return res
    else:
        return res['R']

def model_exact(R0, s0=1):
    if R0 <= 1:
        return 0
    func = lambda r: r + np.log((1-r)/s0) / R0
    fprime = lambda r: 1 - 1/R0 * 1/(1-r)
    x0 = 1-1/R0**2
    try:
        res = newton(func,x0=x0,maxiter=200)
    except RuntimeError as e:
        res = newton(func,x0=0.999,maxiter=200)
    return res


def model_find_inflection_point(t0,R0,s0):
    model = epk.SIRModel(R0, recovery_rate=1)\
               .set_initial_conditions({'S':s0, 'I': 1-s0})
    tmax = -2*np.log(1-s0) / (R0-1)
    t = np.linspace(0,tmax,1001)
    res = model.integrate(t)

    return t[np.argmax(res['I'])]


def sigmoid_final(R0):
    return 2/R0*(1-1/R0)

def new_final(R0):
    return (1-1/R0**2)

def complicated_new_final(R0):
    #return 1 - (-(np.sqrt(108 + 2916/R0**2)/2 - 27/R0)**(1/3)/3 + (np.sqrt(108 + 2916/R0**2)/2 - 27/R0)**(-1/3))**4
    A = np.sqrt(3+81/R0**2) - 9/R0
    B = 3**(1/3)
    return 1 - B/27 * ( (A**(2/3) - B)/A**(1/3) )**4


def plot_final(s0=1):
    R0s = np.linspace(1.001, 3,301)
    exact = []
    for R0 in R0s:
        _exact = model_exact(R0)
        exact.append(_exact)
    new = new_final(R0s)
    m1 = 1-1/(2*R0s-1)
    sig = sigmoid_final(R0s)
    new2 = complicated_new_final(R0s)

    sig_ls = '-.'


    fig, ax = pl.subplots(1,1,figsize=(4.5,3.5))
    pl.plot(R0s[::8], exact[::8], lw=1.5, c='#333333', ls='none',marker='.',ms=5,alpha=1, label='SIR-type models, exact',mfc='w',mec='k')
    handle_sig, = pl.plot(R0s, sig, '-', label='KM, 2(1-1/R$_0$)/R$_0$',color=colors[1],lw=1.3)
    handle_m1, = pl.plot(R0s, m1, '-',label=r'Ω1, 1-1/(2R$_0$-1)',color=colors[4],lw=1.3)
    handle_new, = pl.plot(R0s, new, '-', label=r'Ω2, 1-1/R$_0^2$',color=colors[0],lw=1.3)
    handle_new2, = pl.plot(R0s, new2, '-',label='Ω4',color=colors[2],lw=1.3)
    pl.legend(loc=[0.01,0.6])
    pl.ylabel(r'outbreak size Ω')
    pl.xlabel('basic reproduction number R$_0$')
    pl.text(3.02,sig[-1],'KM',fontdict={'color':handle_sig.get_color()},ha='left',va='center')
    pl.text(3.02,m1[-1],'Ω1',fontdict={'color':handle_m1.get_color()},ha='left',va='center')
    pl.text(3.02,new[-1],'Ω2',fontdict={'color':handle_new.get_color()},ha='left',va='top')
    pl.text(3.02,new2[-1],'Ω4',fontdict={'color':handle_new2.get_color()},ha='left',va='center')
    ax.set_xticks([1,1.5,2,2.5,3])

    ia = ax.inset_axes([0.25,0.12, 0.4,0.26])
    ia.plot([1,3],[0.00,0.06],':',lw=1,c='k')
    ia.plot([1,3],[0.00,0.02],':',lw=1,c='k')
    ia.plot(R0s[1:], 1-new[1:]/exact[1:], lw=1.3,color=handle_new.get_color())

    ndx = np.argmax(1-new[1:]/exact[1:])
    print("m=2 max:", R0s[ndx+1])
    print(1-new[ndx+1]/exact[ndx+1])

    ndx = np.argmax(1-new2[1:]/exact[1:])
    print("m=4 max:", R0s[ndx+1])
    print(1-new2[ndx+1]/exact[ndx+1])

    ndx = np.argmax(1-m1[1:]/exact[1:])
    print("m=1 max:", R0s[ndx+1])
    print(1-m1[ndx+1]/exact[ndx+1])

    ia.plot(R0s[1:], 1-sig[1:]/exact[1:], '-', lw=1.3,color=handle_sig.get_color())
    ia.plot(R0s[1:], 1-new2[1:]/exact[1:],'-',lw=1.3,color=handle_new2.get_color())
    ia.plot(R0s[1:], 1-m1[1:]/exact[1:],'-',lw=1.3,color=handle_m1.get_color())
    #ia.plot([2.25,3.0],[0.06,0.06],':',lw=1,c='k')

    ia.text(0.11,1,'KM',fontdict={'color':handle_sig.get_color()},ha='left',va='top',transform=ia.transAxes)
    ia.text(2.92,0.15,'Ω1',fontdict={'color':handle_m1.get_color()},ha='right',va='bottom')
    ia.text(2.92,0.06,'Ω2',fontdict={'color':handle_new.get_color()},ha='right',va='bottom')
    ia.text(2.92,0.02,'Ω4',fontdict={'color':handle_new2.get_color()},ha='right',va='bottom')

    ia.set_ylabel('rel. err.',loc='top')
    ia.set_yscale('log')

    ia.set_yticks([0.02,0.06,0.2,0.53])
    ia.set_ylim([0.01,0.53])
    ia.yaxis.set_major_formatter(PercentFormatter(xmax=1,decimals=0))
    ia.yaxis.set_label_position("right")
    ia.spines["right"].set_visible(True)
    ia.spines["left"].set_visible(False)
    ia.yaxis.tick_right()

    fig.tight_layout()

    return pl.gca()


def find_time_of_inflection_exact(R0,s0=1-1e-7):
    return model_find_inflection_point(0,R0,s0)

def find_time_of_inflection_KM(R0, s0=1-1e-7):
    A = R0*s0 - 1
    B = np.sqrt((R0*s0-1)**2+2*s0*(1-s0)*R0**2)
    #print(A, B, np.arctanh(A/B))
    t = (2*np.arctanh(A/B)/B)
    return t

def plot_epidemic(R0, s0=1-1e-4, axs=None,plot_final_size_guides=False):

    tnew, new = new_approx(R0, s0)

    t = np.linspace(tnew[0],tnew[-1],10001)
    exact = model_exact_integrated(t, R0, s0)
    sigmoid = sigmoid_approx(t, R0, s0)

    if axs is None:
        fig, axs = pl.subplots(1,2)

    if plot_final_size_guides:
        r_exact_final = model_exact(R0, s0)
        r_new_final = r_of_u(final_u(R0, s0), R0)
        axs[0].plot(t[[0,-1]], 2*[r_exact_final], ':',lw=1,c='#999999')
        axs[0].plot(t[[0,-1]], 2*[r_new_final], ':',lw=1,c=colors[0])
        axs[0].plot(t[[0,-1]], 2*[sigmoid[-1]], ':',lw=1,c=colors[1])
        axs[0].text(t[0],r_exact_final,' exact',va='bottom',ha='left')
        axs[0].text(t[0],r_new_final*0.98,' 1-1/R$_0^2$',va='top',ha='left',c=colors[0])
        axs[0].text(t[0],sigmoid[-1]*0.9,' KM',va='top',ha='left',c=colors[1])


    k = 250
    axs[0].plot(t[::k], exact[::k], c='#333333', marker='o',mfc='w',alpha=1, label='exact',ls='None')
    #axs[0].plot(t, exact, marker='s', mfc='w',mec='k',label='exact')
    axs[0].plot(tnew, new, '--', label='G')
    tpm, rpm = new_approx_power_mean(R0, s0)
    axs[0].plot(tpm, rpm, '-', color=colors[2], lw=1.3, label='M$_{1/3}$')
    axs[0].plot(t, sigmoid, '-', label='KM',lw=1)

    #axs[0].plot(tworse, worse)

    axs[1].plot(t[:-1:k], (np.diff(exact)/np.diff(t))[::k], marker='o',ls='None', c='#333333', mfc='w', alpha=1, label='exact')
    axs[1].plot(tnew[:-1], np.diff(new)/np.diff(tnew), '--', label='G')
    axs[1].plot(tpm[:-1], np.diff(rpm)/np.diff(tpm), '-', color=colors[2], lw=1.3, label='M$_{1/3}$')
    axs[1].plot(t[:-1], np.diff(sigmoid)/np.diff(t), '-', label='KM',lw=1)

    axs[0].set_xlim(t[[0,-1]])
    axs[1].set_xlim(t[[0,-1]])

    axs[0].set_title(f'R$_0$ = {R0:3.1f}')
    #axs[1].plot(tworse[:-1], np.diff(worse)/np.diff(tworse))


def outbreak_size_reduction(R0, Re):
    return (R0**2 - Re**2) / (R0**2 -1)/Re**2

def outbreak_size_reduction_upper(R0, Re):
    return 1-(1-np.exp(-Re)/(1-np.exp(-R0)))

def plot_outbreak_reduction(R0s):
    fig, ax = pl.subplots(1,1,figsize=(3.5,3.5))
    for iR0, R0 in enumerate(R0s):
        Re = np.linspace(1, R0, 31)
        red_ex = 1 - np.array([model_exact(_Re) for _Re in Re]) / model_exact(R0)
        red_re = outbreak_size_reduction(R0, Re)
        #red_exp = outbreak_size_reduction_upper(R0, Re)
        label = 'exact' if iR0 == 0 else ''
        #pl.plot(Re, red_ex, lw=4,c='k',alpha=0.2,label=label)
        pl.plot(Re, red_ex,'.',mfc='w',mec='#333333',label=label,ms=6,c=colors[iR0])
        if iR0 == 0:
            pl.plot(-Re,np.ones_like(Re),lw=2,c='white',alpha=0,label=r'$(R_0^2-R_e^2)/[R_e^2(R_0^2-1)]$')
        pl.plot(Re, red_re, label=f'$R_0$ = {R0:3.1f}')
        #pl.plot(Re, red_exp,ls='-.')
    ax.set_xlabel('reduced reproduction number R$_e$')
    ax.set_ylabel(r'outbreak size reduction $\rho_\Omega$')
    ax.set_xlim(Re[[0,-1]])
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1,decimals=0))
    #ax.set_xscale('log')
    #ax.set_yscale('log')
    ax.legend()
    fig.tight_layout()
    return ax

def plot_t_inflection(s0=1-1e-4, iax=None):
    fig, ax = pl.subplots(1,1,figsize=(3,4))

    #R0s = np.logspace(0.01,1.3,101)
    R0s = np.unique(np.concatenate((1+np.logspace(-2,2,301), [6., 21., 101.])))

    t_sigmoid = []
    t_exact = []
    t_new = []
    t_new_half_Omega = []
    t_new_r_infty = []

    for iR0, R0 in tqdm(enumerate(R0s)):
        t_ex = find_time_of_inflection_exact_precise(R0, s0)
        t_nw = find_inflection_t_and_r_no_pade(s0,R0)[0]
        t_si = find_time_of_inflection_KM(R0, s0)
        t_new_half_Omega.append(find_inflection_t_and_r_power_mean(s0, R0)[0])

        t_sigmoid.append(t_si)
        t_exact.append(t_ex)
        t_new.append(t_nw)
        #t_new_half_Omega.append(t_nw2)
        #t_new_r_infty.append(t_nw3)

    t_sigmoid = np.array(t_sigmoid)
    t_exact = np.array(t_exact)
    t_new = np.array(t_new)
    #t_new_half_Omega = np.array(t_new_half_Omega)
    #t_new_r_infty = np.array(t_new_r_infty)
    ax.plot(R0s-1, t_exact,lw=3,c='k',alpha=0.3,label='exact')
    new_handle, = ax.plot(R0s-1, t_new, label='this work')
    sig_handle, = ax.plot(R0s-1, t_sigmoid, '-.', label='KM (orig.)')
    #half_om_handle, = ax.plot(R0s-1, t_new_half_Omega, label='new approx.')
    #_handle, = ax.plot(R0s-1, t_new_r_infty, label='new approx.')

    pl.close(fig)
    if iax is None:
        fig, iax = pl.subplots(figsize=(3,4))
    else:
        fig = iax.get_figure()
    t_pm = np.array(t_new_half_Omega)
    iax.plot(R0s-1, np.abs(1-t_new/t_exact), '--', color=new_handle.get_color(),label='G')
    iax.plot(R0s-1, np.abs(1-t_pm/t_exact), '-', color=colors[2],label='M$_{1/3}$')
    iax.plot(R0s-1, np.abs(1-t_sigmoid/t_exact), color=sig_handle.get_color(),label='KM')
    #iax.plot(R0s-1, np.abs(1-t_new_half_Omega/t_exact))
    #iax.plot(R0s-1, np.abs(1-t_new_r_infty/t_exact))
    iax.set_yscale('log')
    iax.set_ylim(1e-6, 1)
    iax.set_yticks([1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1])
    iax.set_yticklabels(['0.0001%', '0.001%', '0.01%', '0.1%', '1%', '10%', '100%'])
    iax.minorticks_off()
    iax.tick_params(axis='both', which='major', labelsize='medium')

    ax.set_yscale('log')
    ax.set_xscale('log')

    iax.set_xlabel('basic reproduction number R$_0$-1')
    iax.legend()
    iax.set_ylabel('time of peak prevalence (rel. err.)')
    iax.set_xscale('log')
    #iax.text(0.03,0.97,'rel.err.',transform=iax.transAxes,va='top')

    ax.legend(loc='upper right')

    return iax, R0s, t_exact, t_new, t_sigmoid, t_pm


def plot_approximations():
    fig, ax = pl.subplots(1,1,figsize=(4,3.75))
    x = np.linspace(0.001,1,1001)
    ax.plot(x, -np.log(x),ls='-',lw=4,c='k',alpha=0.3,label=' -ln(s)')
    ax.plot(x, 1/np.sqrt(x)-np.sqrt(x),ls='-',label=r'1/√s - √s')
    ax.plot(x, 2/x**(1/4)-2*x**(1/4),ls='--',color=colors[2],label=r'2/s$^{1/4}$ - 2s$^{1/4}$')
    ax.plot(x, -np.log(x)*(1-x),ls='-',lw=1,color=colors[5],label=r' -(1-s)ln(s)')
    ax.set_xlabel('fraction susceptibles s')
    ax.set_ylim(0,4)
    ax.set_xlim(0,1)
    ax.legend()
    fig.tight_layout()
    return ax

if __name__=="__main__":
    print("This module contains the analytical results and plotting functions.")
    print("Run the Fig*.py scripts to produce the figures of the paper, see README.md.")
