# Time-domain solution from the power mean with exponent 1/3

The closed-form time course in the paper uses the inequality between the logarithmic and the geometric mean. The same construction works for the power mean with $p=1/3$, which is the sharpest upper bound of the logarithmic mean in the power-mean family. The result is again a closed-form parametric curve, and it is far more accurate. Verified numerically on 2026-12-14 with `check_time_domain_power_mean.py`.

## The approximation of the logarithm

For two positive numbers the logarithmic mean is bounded by the power mean with exponent 1/3 (Lin 1974). Applied to 1 and $x=s/s_0$, and written with the variable $v=x^{1/3}$, this gives

```math
-\ln x \approx \frac{8(1-v^3)}{(1+v)^3}
```

The right-hand side is a rational function of $v$. This is what makes the time integral solvable: the geometric mean is rational in $\sqrt{x}$, the power mean with $p=1/3$ is rational in $x^{1/3}$.

## Derivation

We use the two exact relations of the SIR model, with time in units of the infectious period,

```math
r = -\frac{\ln(s/s_0)}{R_0}
```

```math
\frac{dr}{dt} = 1 - s - r
```

With the approximation above we have

```math
s = s_0 v^3
```

```math
r = \frac{8(1-v^3)}{R_0(1+v)^3}
```

where $v$ decreases from $v=1$ at $t=0$. Differentiating $r$ with respect to $v$, the numerator simplifies because $v^2(1+v)+1-v^3=1+v^2$, and we find

```math
\frac{dr}{dv} = -\frac{24}{R_0}\frac{1+v^2}{(1+v)^4}
```

Substituting into $dt=dr/(1-s-r)$ yields

```math
dt = -\frac{24(1+v^2) dv}{(1+v) Q(v)}
```

with the polynomial of degree six

```math
Q(v) = R_0(1+v)^3(1-s_0v^3) - 8(1-v^3)
```

The integrand has a simple pole at $v=-1$ with residue $48/Q(-1)=-3$, and simple poles at the six roots $v_k$ of $Q$. Partial fractions and integration from $v$ to 1 give

```math
t(v) = -3\ln\frac{2}{1+v} + \sum_k B_k \big(\ln(1-v_k) - \ln(v-v_k)\big)
```

```math
B_k = \frac{24(1+v_k^2)}{(1+v_k) Q'(v_k)}
```

Four of the roots are complex, so the logarithms are complex and the sum is real because the roots come in conjugate pairs. Writing the two logarithms separately, as above, keeps the principal branch continuous along the real path from $v$ to 1.

Together with $s(v)$ and $r(v)$ this is a closed-form parametric solution. The prevalence is $j(v)=1-s_0v^3-r(v)$.

## Properties

**Factorisation for a vanishing seed.** For $s_0\rightarrow1$ the polynomial factorises as

```math
Q(v) = (1-v^3)\big(R_0(1+v)^3-8\big)
```

so all six roots are explicit: the three cube roots of unity and $v=2R_0^{-1/3}\omega-1$ with $\omega$ a cube root of unity.

**Final size.** The epidemic ends at the real root $v_f=2R_0^{-1/3}-1$, where $t$ diverges. Hence the final susceptible fraction is $v_f^3=(2R_0^{-1/3}-1)^3$, which is exactly the upper bound $\Omega^{(1/3)}$ of the paper. The time course and the outbreak size bound come from the same approximation, as in the geometric case.

**Time of peak prevalence.** Setting $dj/dv=0$ gives

```math
R_0 s_0 v^2 (1+v)^4 = 8(1+v^2)
```

which has one root $v_p$ in $(0,1)$. The peak time is $t(v_p)$.

**Large reproduction numbers.** For $R_0>8$ the root $v_f$ is negative, which means that the approximate susceptible fraction reaches zero at the finite time $t_d=t(0)$, where $r=8/R_0$. From then on $s=0$ and the recovered fraction relaxes as

```math
r(t) = 1 - \Big(1-\frac{8}{R_0}\Big) e^{-(t-t_d)}
```

The peak always lies before $t_d$, so the peak time is not affected.

## Accuracy

Relative error of the time of peak prevalence against the exact SIR model, for $s_0=1-10^{-4}$:

| $R_0$ | power mean 1/3 | geometric mean (in the paper) | Kermack-McKendrick |
|---|---|---|---|
| 1.1 | 0.000% | -0.35% | -1.5% |
| 2 | +0.005% | -1.1% | -6.1% |
| 3 | +0.02% | -1.2% | -8.9% |
| 6 | +0.06% | -0.9% | -13.3% |
| 11 | +0.11% | -0.06% | -17.0% |
| 21 | +0.15% | +1.5% | -20.7% |
| 51 | +0.09% | +5.2% | not computed |
| 101 | -0.16% | +9.4% | -28.9% |

Largest deviation of the whole curve from the exact solution:

| $R_0$ | recovered $r(t)$ | prevalence $j(t)$ |
|---|---|---|
| 2 | 0.0005 | 0.0001 |
| 5 | 0.0021 | 0.0012 |
| 12 (including the tail after $t_d$) | 0.0008 | 0.0018 |

For comparison, the geometric-mean curve deviates by 0.038 in $r(t)$ at $R_0=5$.

The closed form agrees with direct quadrature of the integrand to 11 digits ($R_0=2.3$, $v=0.8$).

## Other means

- $(2G+A)/3$ (Carlson): rational in $u=\sqrt{x}$, with $-\ln x\approx 6(1-u^2)/(u^2+4u+1)$. Solvable the same way, peak-time error at most 0.45% up to $R_0=101$. Not derived here.
- $G^{2/3}A^{1/3}$ (Leach and Sholander): contains the cube root of $1+x$, so it is not rational in any root of $x$. No closed form by this route.

## What it would mean for the paper

- The time-domain section could present the general recipe once (a mean that is rational in a root of $s$ gives a closed form), with the geometric mean as the simple case and $p=1/3$ as the accurate one.
- A peak-time error of at most 0.16% for all tested $R_0$ is well below the 2.5% reported by Schlickeiser and Kröger, without the Lambert W function. Their number is for the peak of daily new infections, so a direct comparison still needs their formula evaluated for prevalence.
- Price: a polynomial of degree six instead of a cubic, and complex roots for a finite seed.
