# Two-point bounds for smooth convex functions on open sets

[Paper (PDF)](paper/main.pdf)

Yitzchak Shmalo, December 2026. Zenodo: https://doi.org/10.5281/zenodo.24783462

For convex functions with Lipschitz gradient on an open convex set, Drori (J. Convex Anal. 27 (2020), 1303-1314,
arXiv:1812.02419) bounded f(y), given f(x) and the two gradients, by the values B_N <= U_N of a convex program on
N+1 points of the segment [x,y], and conjectured that the bound is attained on an open set. We find all values of
f(y) that occur on some open set: generically an open interval (B,U) given by a one-dimensional variational problem.
Every value in [B_N,U_N] occurs, so the conjecture holds when the open set may depend on N, and U - U_N is of exact
order N^-2. If the domain must contain the tube of radius rho about the segment, the largest value drops to
U - c rho + o(rho) with an explicit c > 0. Hence, for large N, U_N is not attained on the domains for which Drori
proves it.

Files:

- `paper/main.tex`, `paper/main.pdf`: the paper.
- `check_envelope.py`: solves Drori's programs for U_N and B_N directly (cvxpy with the Clarabel solver), computes
  the envelope (B,U) from its dual, checks the exact arithmetic of the two-step example (Theorem 1.4) and the N^-2
  rate (Theorem 1.5), and prints Tables 1 and 2 of Section 8. It needs numpy, scipy and cvxpy. The paper prints U_N
  and B_N in Table 1 to eight digits, and the N = 50 columns of Table 2 from the lines "N = 50 from the finite dual",
  which bound U_N from above; at s = 0.52 the direct solver is 7e-7 higher.
- `check_clearance.py`: evaluates the analytic tube functions of Proposition 7.3, checks their Hessians against
  independent quadrature and finite differences, and fits the slope of Theorem 1.6. It needs numpy and scipy.
- `checks_output.txt`: the output of both scripts, run from a clean copy of this repository. The solver warning at
  its top comes from the degenerate boundary case at the end of `check_envelope.py`, which the script accepts.
- `SHA256SUMS`: checksums of the files above.

To run: `python check_envelope.py` and `python check_clearance.py`, with Python 3.10 or later.
