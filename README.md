# State Estimation of a Nonlinear System using an Extended Kalman Filter

Course project for AE641 (Introduction to Navigation and Guidance), IIT Bombay, under Prof. Arnab Maity.

The code is in MATLAB (`ekf_main.m`). All plots in this README were made by running that file.

## Problem

We have a discrete-time system with two states. We cannot measure the states directly; we only get their sum, with noise. The task is to design an EKF to estimate both states, plot the true and estimated states, and discuss the results.

$$x_1(k+1) = -2x_1(k) + 0.1\,x_1(k)\,x_2(k) + w(k)$$

$$x_2(k+1) = -x_1(k) - 2\,x_2(k)\,x_1(k) + w(k)$$

$$y(k) = x_1(k) + x_2(k) + v(k)$$

Given: $w(k) \sim N(0,2)$, $v(k) \sim N(0,1)$, $\hat{x}(0|0) = [1,\ 1]^T$, $P(0|0) = I$, $y(1) = 2$.

Assumptions we made:
- N(0,2) and N(0,1) are variances, so Q = 2 and R = 1.
- w and v are white Gaussian noise and independent of each other.
- The true initial state is random: x(0) ~ N(x̂(0|0), P(0|0)).
- We run for 50 steps, but stop a run once |x| goes above 1e8, because the system blows up (explained below).

## Model and Jacobians

In vector form: x(k+1) = f(x(k)) + G w(k), y(k) = H x(k) + v(k), with G = [1; 1] and H = [1 1].

State Jacobian:

$$F = \frac{\partial f}{\partial x} = \begin{bmatrix} -2 + 0.1x_2 & 0.1x_1 \\ -1 - 2x_2 & -2x_1 \end{bmatrix}$$

The measurement is linear, so H = [1 1] is constant.

The same w(k) enters both states, so the process noise covariance is G Q Gᵀ = 2·[1 1; 1 1].

## EKF steps

Prediction:
- x̂(k|k-1) = f(x̂(k-1|k-1))
- F evaluated at x̂(k-1|k-1)
- P(k|k-1) = F P(k-1|k-1) Fᵀ + G Q Gᵀ

Update:
- innovation ν = y(k) − H x̂(k|k-1)
- S = H P(k|k-1) Hᵀ + R
- K = P(k|k-1) Hᵀ / S
- x̂(k|k) = x̂(k|k-1) + K ν
- P(k|k) = (I − KH) P(k|k-1) (I − KH)ᵀ + K R Kᵀ (Joseph form, so P stays symmetric)

We also ran a second filter for comparison, which we call FEJ (first-estimate Jacobian). It computes F only once, at x̂(0|0), and uses that same F at every step. Everything else is the same as the standard EKF.

### First step by hand (with y(1) = 2)

```
F(x̂(0|0)) = [-1.9  0.1; -3  -2]
x̂(1|0)    = f([1;1]) = [-1.9; -3]
P(1|0)    = F*I*F' + 2*[1 1;1 1] = [5.62  7.5; 7.5  15]
ν         = 2 - (-1.9 - 3) = 6.9
S         = 5.62 + 7.5 + 7.5 + 15 + 1 = 36.62
K         = [13.12; 22.5] / 36.62 = [0.3583; 0.6144]
x̂(1|1)    = [-1.9 + 0.3583*6.9; -3 + 0.6144*6.9] = [0.5721; 1.2395]
P(1|1)    = [0.9194  -0.5612; -0.5612  1.1756]
```

The MATLAB code prints the same numbers. The off-diagonal of P(1|1) is negative: we measured x1 + x2, so if x1 is more, x2 must be less.

### Observability

At x̂(0|0), O = [H; HF] = [1 1; -4.9 -1.9], which has rank 2. So both states can be recovered from y, even though y is only their sum.

## Why the true states blow up

The system has two fixed points:

| Fixed point | Eigenvalues of F | Stable? |
|---|---|---|
| (0, 0) | 0, −2 | No |
| (−30/61, 30) | 2.72, −0.74 | No (saddle) |

There is no stable equilibrium. Also, the x1·x2 terms make the states grow very fast once they are bigger than about 10. In 1000 simulations, no run lasted 50 steps: |x| crossed 1e8 after step 5 in the median run (4 at minimum, 14 at maximum). Our earlier attempt ran all 50 steps without a stop condition, and the values reached around 1e210 by step 17.

## How to run

Open MATLAB in this folder and run:

```matlab
ekf_main
```

It needs MATLAB R2020a or newer (for `exportgraphics`); no toolboxes are needed. The script takes a few seconds. It saves all plots to `results/` and the printed output to `results/output.txt`. The random seeds are fixed, so you get the same plots every time.

## Results

### Typical run (seed 122)

![states](results/states_typical.png)

The y-axis is sign(x)·log10(1+|x|), so small values and very large values both fit on one plot. The EKF estimate follows the true state at every step. At the start the states are small (around 1), about the same size as the noise, so the estimate is only roughly right. After step 7 the states become large, and the estimate is almost exactly on the true value.

![error](results/error_typical.png)

The estimation error stays inside the ±2σ bounds from the filter covariance. NEES for this run is between 0.36 and 2.57 at every step (the 95% limit for 2 states is 5.99).

![std vs fej](results/std_vs_fej_typical.png)

With the same measurements, the FEJ filter diverges. Its error grows to about 1e27 by step 10, while the standard EKF's error stays around 1.

### A run where the EKF loses track (seed 139)

![states hard](results/states_hard_case.png)

![error hard](results/error_hard_case.png)

Up to step 4 the EKF gets the sum x1 + x2 roughly right, but splits it wrongly between x1 and x2 (true [−3.58, −0.38], estimate [−0.25, −4.00]). The F matrix is then computed at a wrong point, and the −2 eigenvalue keeps flipping and amplifying the error. From step 5 to 8 the error is outside the 2σ bounds (NEES goes up to 317). At step 9 the true states are large, the measurement dominates the noise, and the filter recovers (NEES 0.70).

### Monte Carlo (1000 runs)

![monte carlo](results/monte_carlo.png)

| Step | Runs left | Rel. error EKF | Rel. error FEJ | NEES EKF | NEES FEJ |
|---|---|---|---|---|---|
| 1 | 1000 | 0.336 | 0.336 | 1.46 | 1.46 |
| 2 | 1000 | 0.187 | 0.226 | 1.74 | 4.17 |
| 3 | 1000 | 0.037 | 0.359 | 1.66 | 297 |
| 4 | 1000 | 0.0012 | 1.0 | 1.57 | 1.8e6 |
| 5 | 759 | 1.3e-4 | 3.16 | 1.69 | 1.4e10 |
| 7 | 215 | 5.5e-5 | 99.4 | 1.69 | 3.9e14 |
| 9 | 50 | 1.5e-4 | 7.1e9 | 2.04 | 1.5e30 |

All values are medians over the runs still going at that step. The full table is in `results/output.txt`.

## Observations

1. The true system itself is unstable, so the states blow up whatever filter we use. That is not a filter problem. A good filter should still follow the states while they grow.
2. The standard EKF does follow them. The median relative error falls from 34% at step 1 to about 0.01% by step 5, and the median NEES stays at about 1.5 to 2, close to the expected value of 2.
3. The EKF is not perfect when the states are small. In about 11% of runs, NEES went above 13.8 (the 99.9% limit) at least once, like in seed 139. This happens when the linearisation point is wrong.
4. The FEJ filter fails on this system. F at [1, 1] has small entries, but the actual F has entries like −2x1 and −2x2, which become very large. With the frozen F, the filter thinks it is much more certain than it really is, the gain becomes too small, and it stops using the measurement. Its estimate then blows up even faster than the true state (NEES around 1e10 by step 5).
5. So for a strongly nonlinear system like this one, the Jacobian has to be updated every step. A fixed Jacobian only works if the state stays close to the linearisation point.

## Files

- `ekf_main.m`: the whole code (model, EKF, FEJ, single runs, Monte Carlo, plots)
- `results/`: plots and `output.txt`

## Things that can be tried next

- UKF or particle filter, which may do better when the states are small and the EKF linearises at a wrong point
- Iterated EKF
- Increasing Q when NEES/NIS goes out of bounds
