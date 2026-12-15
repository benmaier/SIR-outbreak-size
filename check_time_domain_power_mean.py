import numpy as np
from scipy.integrate import quad, solve_ivp
from scipy.optimize import brentq
def setup(R0,s0):
    Q=R0*np.poly1d([1,1])**3*np.poly1d([-s0,0,0,1])-8*np.poly1d([-1,0,0,1])
    vk=Q.roots.astype(complex); B=24*(1+vk**2)/((1+vk)*Q.deriv()(vk)); return Q,vk,B
def t_of_v(v,R0,s0):
    Q,vk,B=setup(R0,s0)
    return (-3*np.log(2/(1+v))+np.sum(B*(np.log(1-vk)-np.log(v-vk)))).real
def v_peak(R0,s0):
    r=(R0*s0*np.poly1d([1,0,0])*np.poly1d([1,1])**4-8*np.poly1d([1,0,1])).roots
    r=r[(abs(r.imag)<1e-10)&(r.real>0)&(r.real<1)].real; return r.max()
def texact(R0,s0):
    f=lambda t,y:[-R0*y[0]*y[1],y[1]*(R0*y[0]-1)]; ev=lambda t,y:R0*y[0]-1; ev.terminal=True
    return solve_ivp(f,[0,1e6],[s0,1-s0],events=ev,rtol=1e-11,atol=1e-20).t_events[0][0]
R0,s0=2.3,1-1e-4; Q,vk,B=setup(R0,s0); print('roots',np.round(vk,4)); print('Q(-1)',Q(-1),'sum B',B.sum())
v=0.8; print('closed',t_of_v(v,R0,s0),'quad',quad(lambda w:24*(1+w*w)/((1+w)*Q(w)),v,1,points=[1-1e-3,1-1e-5])[0])
s0=1-1e-4
print('R0  v_peak  (1/R0s0)^(1/3)  t_exact  t_closed  relerr   final v (real root in (-1,1)) vs 2R0^-1/3-1')
for R0 in (1.1,1.5,2,3,6,11,21,51,101):
    vp=v_peak(R0,s0); te=texact(R0,s0); tc=t_of_v(vp,R0,s0); Q,vk,B=setup(R0,s0); rr=vk[abs(vk.imag)<1e-9].real; rr=rr[(rr<1-1e-9)]
    print(f'{R0:5} {vp:.5f} {(1/(R0*s0))**(1/3):.5f} {te:8.4f} {tc:8.4f} {tc/te-1:+.5f}  {np.round(rr,5)} {2*R0**(-1/3)-1:.5f}')
# full-curve accuracy incl. tail for R0>8
for R0 in (2,5,12):
    sol=solve_ivp(lambda t,y:[-R0*y[0]*y[1],y[1]*(R0*y[0]-1)],[0,200],[s0,1-s0],rtol=1e-11,atol=1e-16,dense_output=True)
    Q,vk,B=setup(R0,s0); rr=vk[abs(vk.imag)<1e-9].real; vf=max(rr[rr<1-1e-9].max(),0)
    vs=np.linspace(1,vf,4000)[1:-1] if vf>0 else np.linspace(1,0,4000)[1:]
    ts=np.array([t_of_v(v,R0,s0) for v in vs]); rs=8*(1-vs**3)/(R0*(1+vs)**3); ss=s0*vs**3; js=1-ss-rs
    ex=sol.sol(ts); m=ts<200
    line=f'R0={R0}: max|r-r_ex|={abs(rs-(1-ex[0]-ex[1]))[m].max():.5f} max|j-j_ex|={abs(js-ex[1])[m].max():.5f} monotone={bool((np.diff(ts)>0).all())}'
    if vf==0:
        td=ts[-1]; r0=8/R0; tt=np.linspace(td,td+10,200); rt=1-(1-r0)*np.exp(-(tt-td)); e2=sol.sol(tt); line+=f' depletion time={td:.4f} tail max|r-r_ex|={abs(rt-(1-e2[0]-e2[1])).max():.5f}'
    print(line)

# ---- Carlson mean (2G+A)/3, u = sqrt(s/s0) ----
def csetup(R0,s0):
    D=np.poly1d([1,4,1]); Pp=np.poly1d([R0])*D*np.poly1d([-s0,0,1])-np.poly1d([-6,0,6]); F=D*Pp
    a=F.roots.astype(complex); A=24*(a**2+a+1)/F.deriv()(a); return Pp,F,a,A
def t_of_u_c(u,R0,s0):
    Pp,F,a,A=csetup(R0,s0); return np.sum(A*(np.log(1-a)-np.log(u-a))).real
def u_peak_c(R0,s0):
    r=(np.poly1d([R0*s0,0])*np.poly1d([1,4,1])**2-np.poly1d([12,12,12])).roots
    return r[(abs(r.imag)<1e-10)&(r.real>0)&(r.real<1)].real.max()
print('--- Carlson')
R0,s0=2.3,1-1e-4; Pp,F,a,A=csetup(R0,s0); u=0.7
print('closed',t_of_u_c(u,R0,s0),'quad',quad(lambda w:24*(w*w+w+1)/F(w),u,1,points=[1-1e-3,1-1e-5])[0],'roots',np.round(a,4))
for R0 in (1.5,2,3,6,11,21,51,101):
    te=texact(R0,s0); Pp,F,a,A=csetup(R0,s0); rr=Pp.roots; rr=rr[abs(rr.imag)<1e-9].real; rr=rr[rr<1-1e-9].max()
    print(f'{R0:5} peak relerr {t_of_u_c(u_peak_c(R0,s0),R0,s0)/te-1:+.5f}  final u {rr:.5f} vs {-2+np.sqrt(3+6/R0):.5f}')
