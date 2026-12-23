---
title: Non-linear resistor network
kicker: "01 · Numerical problem 7 · multivariable Newton–Raphson"
lead: "Two coupled node voltages, two cubic resistors, one 2×2 Jacobian derived by hand. Solved with Newton–Raphson, confirmed by bisection on a reduced equation and by a power balance."
---

Every number on this page is printed by `python code/numerical.py`; the full output is in
[results/numerical_output.txt](https://github.com/BurakGundebahar/eee213/blob/main/results/numerical_output.txt).

## 1. Problem statement

<figure>
<img src="figures/circuit.svg" alt="Circuit: DC source Vs through R1 to node 1, R2 from node 1 to node 2, a cubic non-linear resistor from each node to ground">
<figcaption><b>Figure 1.</b> The network: a 10 V DC source, two linear resistors and two cubic non-linear resistors (varistor-like) from the nodes to ground.</figcaption>
</figure>

**Model and assumptions.** Steady DC state; ideal source and wires; R1 and R2 obey Ohm's law; each
non-linear element conducts exactly $$I = K V^3$$, independent of temperature; node voltages are positive.

**Unknowns.** The node voltages $$V_1$$ and $$V_2$$, in V.

| Symbol | Meaning | Value | Source |
|---|---|---|---|
| $$V_s$$ | Source voltage | 10 V | Stated assumption |
| $$R_1$$ | Series resistor | 1 kΩ | Stated assumption |
| $$R_2$$ | Coupling resistor | 2 kΩ | Stated assumption |
| $$K_1$$ | Cubic coefficient, node 1 | 0.5 mA/V³ | Stated assumption |
| $$K_2$$ | Cubic coefficient, node 2 | 0.2 mA/V³ | Stated assumption |

**Question.** What are the steady node voltages $$V_1$$, $$V_2$$, and how is the source power shared
between the elements?

## 2. Derivation

Kirchhoff's current law at each node gives two residuals; every term is a current in A:

$$
f_1(V_1,V_2) = \frac{V_1 - V_s}{R_1} + K_1 V_1^3 + \frac{V_1 - V_2}{R_2} = 0
$$

$$
f_2(V_1,V_2) = \frac{V_2 - V_1}{R_2} + K_2 V_2^3 = 0
$$

The Jacobian, derived by hand (entries in A/V):

$$
J = \begin{bmatrix}
\dfrac{1}{R_1} + \dfrac{1}{R_2} + 3K_1V_1^2 & -\dfrac{1}{R_2} \\[2mm]
-\dfrac{1}{R_2} & \dfrac{1}{R_2} + 3K_2V_2^2
\end{bmatrix}
$$

J is symmetric, and both its diagonal entries and its determinant are positive for every $$V_1$$,
$$V_2$$, so it is positive definite: it is never singular, and the two equations have only one solution.

## 3. Method

Multivariable Newton–Raphson: at each iteration solve $$J\,\Delta\mathbf V = -\mathbf f$$ with
`np.linalg.solve`, then $$\mathbf V \leftarrow \mathbf V + \Delta\mathbf V$$.

| Setting | Value |
|---|---|
| Start | $$V_1 = V_2 = 1$$ V |
| Convergence criterion | $$\max\lvert\Delta V\rvert < 10^{-9}$$ V **and** $$\max\lvert f\rvert < 10^{-12}$$ A |
| Iteration limit | 50 iterations (count); the script stops with an error if reached |

## 4. Results

| It | $$V_1$$ (V) | $$V_2$$ (V) | max\|f\| (A) | max\|ΔV\| (V) |
|---:|---:|---:|---:|---:|
| 0 | 1.0000000000 | 1.0000000000 | 8.500e-03 | – |
| 1 | 4.0327868852 | 2.1967213115 | 2.774e-02 | 3.033e+00 |
| 2 | 2.9514682507 | 1.6834549218 | 6.441e-03 | 1.081e+00 |
| 3 | 2.5007982393 | 1.4355388889 | 8.534e-04 | 4.507e-01 |
| 4 | 2.4197317627 | 1.3781998058 | 2.439e-05 | 8.107e-02 |
| 5 | 2.4172404265 | 1.3757360048 | 2.252e-08 | 2.491e-03 |
| 6 | 2.4172380476 | 1.3757322104 | 2.052e-14 | 3.794e-06 |
| **7** | **2.4172380476** | **1.3757322104** | **5.421e-19** | **7.996e-12** |

**Result:** $$V_1$$ = 2.417238 V, $$V_2$$ = 1.375732 V after 7 iterations (count).

<figure>
<img src="figures/newton_convergence.png" alt="Semilog plot of the largest KCL residual and the Newton step against iteration number">
<figcaption><b>Figure 2.</b> Newton convergence from V1 = V2 = 1 V: largest KCL residual max|f| (A) and step max|ΔV| (V) against iteration (count), logarithmic vertical axis. Both change slowly for four iterations and then fall quadratically (the step goes 2.5e-3 → 3.8e-6 → 8.0e-12 V); the step passes the 1e-9 V tolerance at iteration 7.</figcaption>
</figure>

## 5. Verification

| Check | Result | Agreement |
|---|---|---|
| Hand-derived Jacobian vs forward difference, h = 1e-6 V, at V1 = V2 = 1 V | Entries of order 1e-3 A/V | largest difference 1.50e-09 A/V |
| **Independent check:** bisection on the reduced equation (from $$f_2$$: $$V_1 = V_2 + R_2K_2V_2^3$$, substituted into $$f_1$$), V2 in [0, 10] V, 44 halvings | V1 = 2.417238 V, V2 = 1.375732 V | \|ΔV1\| = 3.10e-13 V, \|ΔV2\| = 9.46e-14 V |
| Five other starting values: (0, 0), (10, 10), (10, 0), (−10, 10) and (100, 100) V | Same solution after 10 to 15 iterations | difference below 1e-12 V |
| KCL residuals at the solution | f1 = −5.42e-19 A, f2 = 1.08e-19 A | ≈ 0 A |
| Power balance | Source 75.827620 mW; dissipated: R1 57.498279, R2 0.542367, NL1 17.070557, NL2 0.716417 mW | difference 1.39e-17 W |

The finite-difference difference (1.5e-9 A/V) is of the order of the step h times the second
derivative, as expected for a correct Jacobian; an error in one entry would show a difference of
order 1e-3 A/V.

## 6. Interpretation

<figure>
<img src="figures/source_sweep.png" alt="Node voltages V1 and V2 against the source voltage from 0 to 50 V, compared with V1 without the cubic elements">
<figcaption><b>Figure 3.</b> Node voltages (V) against the source voltage (V), 0 to 50 V, solved with the same Newton code. Without the cubic elements no current would flow and V1 would equal the source voltage (dashed). With them V1 is 2.417 V at 10 V and 4.456 V at 50 V.</figcaption>
</figure>

- **Claim:** the cubic element at node 1 acts as a voltage limiter. **Evidence:** when the source rises
  from 10 V to 50 V, V1 rises only from 2.417 V to 4.456 V; near 10 V, one extra volt at the source
  raises V1 by 99 mV (Figure 3).
- At 10 V the element draws 7.06 mA of the 7.58 mA source current (93.1 %), and only 0.52 mA flows on
  through R2 to node 2. V1 is 24.2 % of the source voltage.
- R1 dissipates 75.8 % of the 75.83 mW source power and NL1 22.5 %, so most of the power is lost in
  the series resistor, as in a varistor surge limiter.
- **Limitation:** the elements are assumed exactly cubic and temperature-independent. A real varistor
  heats as it dissipates (17.07 mW in NL1 here), which changes its characteristic, so the result holds
  only for the ideal model.
