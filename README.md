# Unitary group integrals via Gaussian conditioning

**Claude 5.2 Fable and Teo 2.1 Lynx**, December 2026

We show that the polynomial integrals over the first p rows of U_N can be written as integrals over the Lagrange multipliers of the orthogonality conditions, the columns contributing independently, via Wick moments, for a covariance which is not Hermitian in general. At p = 2 this gives a one-variable formula, and the 2 × 2 integrals as balanced hypergeometric series. We then study the integrals of ∏ |u_ij|^2k with k → ∞, whose maximum points are the partial complex Hadamard matrices. For p rows, with N big, the asymptotics are governed by the random walk of the phases, the constant being an explicit multiple of the density at 0 of this walk. In the square case the power of k defines an analytic dimension of the complex Hadamard manifold, lying between its dimension and its defect, which depends on the arithmetic of N, and which detects the real Hadamard matrices, and the conference matrices. We compare it with an algebraic counterpart, coming from the deformation theory of the complex Hadamard matrices.

## Summary

- **Gaussian conditioning.** The integrals over the first p rows of U_N as integrals over the Lagrange multipliers of the orthogonality conditions, the column factors being Wick moments, which vanish for unequal degrees.
- **Two rows.** A one-variable formula, giving the flipping, compression and transmutation properties, and the 2 × 2 integrals as balanced 4F3 series of Racah type, and as very-well-poised 7F6 series, with an arbitrary exponent e ∈ N in the place of the parity from the orthogonal case.
- **Random walk asymptotics.** I(k𝕀_p, k𝕀_p) ≃ C_pN N^-pNk k^-p(N-1)/2 for N > 2p(p−1), with C_pN being an explicit multiple of the density at 0 of the random walk of the phases, whose returns to 0 are the partial complex Hadamard matrices. At p = 2 this holds for N = 3 and N ≥ 5, and at N = 4 there is a logarithm, the integral being ≃ (9π/256) 4^-8k k^-3 log k.
- **Analytic dimension.** In the square case I_N(k) ≃ C N^-N²k k^-λ_N (log k)^m_N, and d_N = (N−1)² − 2λ_N satisfies max(δ_N, D_N/2) ≤ a_N ≤ d_N ≤ D_N, with δ_N being the dimension of the complex Hadamard manifold, and D_N the maximal defect.
- **Algebraic dimension.** The number a_N, constructed from the defects, from the dimensions of the families of matrices having constant defect, and from the orders up to which the first order deformations extend, with a_N ≥ (N−1)(N−2)/4 when a real Hadamard matrix exists, a_N ≥ (N−2)²/6 when a symmetric conference matrix exists, and a_N ≥ (N−1)(N−q)/(2q) at N = q^n.
- **Small N.** a_N = d_N = 0 at N = 2, 3, 5, then a_4 = d_4 = 3/2, with I_4(k) ≃ C · 4^-16k k^-15/4, then a_6 ≥ 4, a_7 ≥ 2, and lower bounds up to N = 16.
- **Thermodynamics.** λ_N is the heat capacity at zero temperature of the Gibbs measure with density proportional to ∏ |u_ij|^2k, and Metropolis sampling gives 1.6, 4.0, 10.5, 8.0, 10.3, 27.5, 23.6, 51.9 for d_N at N = 4, 6, 8, 9, 10, 12, 14, 16, to be compared with the lower bounds 3/2, 4, 21/2, 8, 32/3, 55/2, 24, 105/2 for a_N.

## Contents

- `045.pdf`, `045.tex`: the paper.
- 15 Python programs, 1 C program, and the logs of their runs, as follows.

## Programs

| File | Content | Section |
|------|---------|---------|
| `wg.py` | Exact Weingarten integrals over O_N, by inverting the Gram matrices of pairings, used by unitary.py | 1 |
| `unitary.py` | Exact Weingarten integrals over U_N, and the two-row formula, in exact arithmetic | 1, 2 |
| `threerows.py` | The multiplier formula at p = 3, by cubature over the multipliers | 1 |
| `racah.py` | The 4F3 and 7F6 series, and the Jacobi connection coefficients, 1944 cases | 3 |
| `legendre.py` | Exact values and growth rates of the two-row integrals, via Legendre polynomials | 4, 5 |
| `laplace.py` | Two-row Laplace constants, via the planar random walk, against exact values extrapolated in 1/k | 5 |
| `hessian.py` | Hessians at the two-row maximum points, which are the closed polygons with N unit sides | 5 |
| `defect.py` | Defects of the Fourier, Dita, Tao, Paley, Petrescu and conference matrices, and of Dita deformations | 7 |
| `scan.py` | Random search for complex Hadamard matrices of order N, with the histogram of their defects | 7 |
| `germ.py` | The function to be integrated at N = 4, around the real Hadamard matrix, after reduction to 3 variables | 7 |
| `quartic.py` | The quartic form at the real Hadamard matrices, and second order deformations, including the conference matrices | 7 |
| `seven.py` | Exact computations at N = 7, for the Petrescu family: defects, and second order deformations | 7 |
| `orders.py` | Orders up to which a random first order deformation extends, for various matrices | 7 |
| `heat.c` | Metropolis sampling of the Gibbs measure on U_N | 8 |
| `heat.py` | Driver for heat.c: chains started at known matrices or at random, cooling, and identification of the endpoints | 8 |
| `residuals.py` | The measurements of all the chains, against the lower bounds for a_N | 8 |

The output of each program is in the corresponding `_log.txt` file, with the 4 types of runs of heat.py being in `heat_log.txt`, `anneal_log.txt`, `long_log.txt` and `conference_log.txt`.

## Running the code

The Python programs need Python 3, NumPy and SciPy, and are run from the folder containing them, for instance:

```
python3 racah.py
python3 legendre.py 5 40
python3 laplace.py
python3 defect.py
python3 scan.py 6 200
python3 seven.py
python3 quartic.py
python3 orders.py
```

The sampler is compiled first, then run via its driver, in 4 ways:

```
cc -O3 -o heat heat.c -lm && python3 heat.py
python3 heat.py anneal 6 7 8
python3 heat.py long 7 9 10
python3 heat.py conference
python3 residuals.py
```

Most of the programs take from a few seconds to a few minutes, with orders.py and the runs of heat.py being longer.

