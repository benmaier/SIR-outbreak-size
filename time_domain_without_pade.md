# Time-domain solution for m = 2 without the Padé step

Replaces the route in Sec. "Temporal Evolution and Time of Maximum Prevalence" of the outbreak size paper. The Padé approximant of the square root is not needed: a change of variable makes the integral exact. Verified numerically on 2026-12-14 (script at the end).

## Why the Padé step hurts

The paper inserts $\sqrt{1+x}\approx(3x+4)/(x+4)$ into $s(r)$. The square root grows without bound, the approximant saturates at 3. As a result the plateau of the approximate $r(t)$ falls with growing $R_0$ instead of approaching $1-1/R_0^2$:

| $R_0$ | exact $\Omega$ | $1-1/R_0^2$ | plateau with Padé |
|---|---|---|---|
| 1.7 | 0.691 | 0.654 | 0.652 |
| 2.3 | 0.862 | 0.811 | 0.787 |
| 3 | 0.940 | 0.889 | 0.793 |
| 5 | 0.993 | 0.960 | 0.621 |
| 10 | 1.000 | 0.990 | 0.358 |

## Derivation

Start from the two exact relations of the SIR model, with time in units of the infectious period:

```math
r = -\frac{\ln(s/s_0)}{R_0}
```

```math
\frac{dr}{dt} = 1 - s - r
```

Apply the logarithm approximation with $m=2$, which reads $-\ln x \approx 1/\sqrt{x} - \sqrt{x}$, and use the variable $u=\sqrt{s/s_0}$. It runs from $u=1$ at $t=0$ downwards. Then

```math
s = s_0 u^2
```

```math
r = \frac{1}{R_0}\Big(\frac{1}{u} - u\Big)
```

```math
dr = -\frac{1+u^2}{R_0 u^2} du
```

Inserting this into $dt = dr/(1-s-r)$ gives a rational integrand, without any further approximation:

```math
dt = -\frac{(1+u^2) du}{u q(u)}
```

```math
q(u) = -R_0 s_0 u^3 + u^2 + R_0 u - 1
```

For $s_0=1$ the cubic factorises as $q(u) = -(R_0 u - 1)(u^2-1)$, with roots $1/R_0$, $1$ and $-1$. For $s_0<1$ the three roots $u_k$ stay real and move slightly: one just above 1, one near $1/R_0$, one near $-1$. They have closed forms (Cardano).

Partial fractions give

```math
\frac{1+u^2}{u q(u)} = -\frac{1}{u} + \sum_k \frac{B_k}{u-u_k}
```

```math
B_k = \frac{1+u_k^2}{u_k q'(u_k)}
```

and integrating from $u$ to 1 yields the solution

```math
t(u) = \ln u + \sum_k B_k \ln\frac{1-u_k}{u-u_k}
```

Together with $r(u)$ and $s(u)$ above this is a parametric closed form of the whole epidemic curve. The prevalence is $j(u) = 1 - s_0u^2 - (1/u-u)/R_0$.

## Consequences

**Plateau.** The curve ends at the root $u_f$ of $q$ near $1/R_0$, where $t$ diverges. For $s_0\rightarrow1$ this is $u_f=1/R_0$, so the final size is $r = (R_0 - 1/R_0)/R_0 = 1-1/R_0^2$. The time-domain solution is now consistent with $\Omega_2$ for every $R_0$.

**Time of peak prevalence.** Setting $dj/du=0$ gives a second cubic,

```math
2R_0s_0u^3 - u^2 - 1 = 0
```

which has exactly one positive root $u_p$. The peak time is $t(u_p)$. No numerical root search in $r$ is needed any more, only the roots of two cubics.

## Accuracy of the peak time

Relative error against the exact SIR peak time, for $s_0=1-10^{-4}$ (the value used in Fig. 3 of the paper):

| $R_0$ | exact $t$ | without Padé | with Padé (paper) | Kermack-McKendrick |
|---|---|---|---|---|
| 1.1 | 51.37 | -0.4% | -0.4% | -1.5% |
| 1.5 | 16.05 | -0.8% | -0.8% | -4.0% |
| 2 | 9.07 | -1.1% | -1.1% | -6.1% |
| 3 | 4.99 | -1.2% | -1.4% | -8.9% |
| 6 | 2.20 | -0.9% | -2.9% | -13.3% |
| 11 | 1.17 | -0.1% | -5.8% | -17.0% |
| 21 | 0.62 | +1.5% | -9.7% | -20.7% |
| 101 | 0.14 | +9.4% | -18.8% | -28.9% |

For $s_0=1-10^{-7}$ all errors shrink: without Padé the error stays below 1% in magnitude up to $R_0=21$ and reaches +6.3% at $R_0=101$.

The curve itself is as good as $\Omega_2$ allows: at $R_0=5$ the largest deviation of $r(t)$ from the exact solution is 0.038, close to the plateau error $0.993-0.960$.

## What changes in the paper

- Replace the equations for $s(r)$, $t(r)$, $p(y)$, $\phi$ and the peak condition by the three displays above plus the cubic for $u_p$.
- Appendix B (inflection time) becomes one line.
- Fig. 3 has to be regenerated. Panel a can then show a larger $R_0$, panel b improves for $R_0>3$.
- The sentence "more of an academic rather than a strictly practical advancement" can be softened: the peak time is now a closed form.

## Verification

The closed form was checked against direct quadrature of the integrand (agreement to 11 digits at $R_0=2.3$, $u=0.7$), the roots were confirmed to be real, and the tables above were produced against a direct integration of the SIR equations. The functions are `t_of_u`, `new_approx` and `find_inflection_t_and_r_no_pade` in `theory.py`.
