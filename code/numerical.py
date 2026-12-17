"""EEE213 term project, numerical page: problem 7, non-linear resistor network.

Run from the repository folder:
    python code/numerical.py

Two node voltages V1, V2; DC source Vs through R1 to node 1, R2 between the nodes,
a cubic non-linear resistor I = K*V^3 from each node to ground.
Solved with multivariable Newton-Raphson; checked by bisection on one reduced
equation, by a finite-difference Jacobian and by a power balance.
All quantities in SI units: V, A, ohm, A/V^3.
Prints every number shown on the numerical page and saves it to
results/numerical_output.txt; saves the figure to figures/newton_convergence.png.
"""
from pathlib import Path
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "figures" / "newton_convergence.png"
OUT = ROOT / "results" / "numerical_output.txt"

# Parameters (all stated assumptions, see numerical page section 1.2)
VS = 10.0        # source voltage [V]
R1 = 1e3         # series resistor [ohm]
R2 = 2e3         # coupling resistor [ohm]
K1 = 0.5e-3      # cubic coefficient, node 1 [A/V^3]
K2 = 0.2e-3      # cubic coefficient, node 2 [A/V^3]

V_START = np.array([1.0, 1.0])   # starting value [V]
TOL_DV = 1e-9                    # stop when max |dV| < TOL_DV [V] ...
TOL_F = 1e-12                    # ... and max |f| < TOL_F [A]
MAX_ITER = 50                    # give up after this many iterations
FD_STEP = 1e-6                   # finite-difference step for the Jacobian check [V]


def f(v):
    """KCL residuals at node 1 and node 2, in A."""
    v1, v2 = v
    return np.array([
        (v1 - VS) / R1 + K1 * v1**3 + (v1 - v2) / R2,
        (v2 - v1) / R2 + K2 * v2**3,
    ])


def jacobian(v):
    """Jacobian of f, derived by hand, in A/V."""
    v1, v2 = v
    return np.array([
        [1 / R1 + 1 / R2 + 3 * K1 * v1**2, -1 / R2],
        [-1 / R2, 1 / R2 + 3 * K2 * v2**2],
    ])


def jacobian_fd(v, h=FD_STEP):
    """Forward-difference Jacobian, used only to check jacobian()."""
    j = np.zeros((2, 2))
    f0 = f(v)
    for k in range(2):
        vp = np.array(v, dtype=float)
        vp[k] += h
        j[:, k] = (f(vp) - f0) / h
    return j


def newton(v0, tol=TOL_DV, tol_f=TOL_F, max_iter=MAX_ITER):
    """Multivariable Newton-Raphson. Returns (v, history, converged).

    history rows: (iteration, V1, V2, largest |f| [A], max |dV| [V]).
    """
    v = np.array(v0, dtype=float)
    history = [(0, v[0], v[1], float(np.max(np.abs(f(v)))), float("nan"))]
    for it in range(1, max_iter + 1):
        dv = np.linalg.solve(jacobian(v), -f(v))
        v = v + dv
        step = float(np.max(np.abs(dv)))
        history.append((it, v[0], v[1], float(np.max(np.abs(f(v)))), step))
        if step < tol and history[-1][3] < tol_f:
            return v, history, True
    return v, history, False


def reduced(v2):
    """f1 after eliminating V1 with f2: V1 = V2 + R2*K2*V2^3. In A."""
    v1 = v2 + R2 * K2 * v2**3
    return f(np.array([v1, v2]))[0]


def bisection(g, a, b, tol=1e-12, max_iter=200):
    """Bisection on [a, b]; g(a) and g(b) must have opposite signs."""
    ga = g(a)
    if ga * g(b) > 0:
        sys.exit("Bisection: no sign change on the bracket")
    for n in range(1, max_iter + 1):
        m = 0.5 * (a + b)
        gm = g(m)
        if ga * gm <= 0:
            b = m
        else:
            a, ga = m, gm
        if b - a < tol:
            return 0.5 * (a + b), n
    return 0.5 * (a + b), max_iter


class Tee:
    """Write to the console and to a file at the same time."""

    def __init__(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.file = open(path, "w", encoding="utf-8")
        self.console = sys.stdout

    def write(self, s):
        self.console.write(s)
        self.file.write(s)

    def flush(self):
        self.console.flush()
        self.file.flush()


def main():
    sys.stdout = Tee(OUT)
    FIG.parent.mkdir(parents=True, exist_ok=True)
    # ---------------- Jacobian check ----------------
    print("=== Jacobian check: hand-derived vs finite difference ===")
    j_hand = jacobian(V_START)
    j_fd = jacobian_fd(V_START)
    print(f"At V = ({V_START[0]:.1f}, {V_START[1]:.1f}) V, h = {FD_STEP:.0e} V")
    print(f"Hand-derived J [A/V]:\n{j_hand}")
    print(f"Finite-difference J [A/V]:\n{j_fd}")
    print(f"Largest difference: {np.max(np.abs(j_hand - j_fd)):.2e} A/V")

    # ---------------- Newton iteration ----------------
    print("\n=== Newton-Raphson iteration table ===")
    print(f"Start V1 = V2 = {V_START[0]:.1f} V, stop when max|dV| < {TOL_DV:.0e} V "
          f"and max|f| < {TOL_F:.0e} A, max {MAX_ITER} iterations")
    v, history, converged = newton(V_START)
    print(f"{'it':>3} {'V1 [V]':>16} {'V2 [V]':>16} {'max|f| [A]':>12} {'max|dV| [V]':>12}")
    for it, v1, v2, res, step in history:
        step_s = "-" if np.isnan(step) else f"{step:.3e}"
        print(f"{it:>3} {v1:>16.10f} {v2:>16.10f} {res:>12.3e} {step_s:>12}")
    if not converged:
        sys.exit(f"Newton did not converge in {MAX_ITER} iterations")
    n_iter = history[-1][0]
    print(f"Converged in {n_iter} iterations")
    print(f"Result: V1 = {v[0]:.6f} V, V2 = {v[1]:.6f} V")
    print(f"KCL residuals: f1 = {f(v)[0]:.2e} A, f2 = {f(v)[1]:.2e} A")

    # ---------------- Independent check: bisection ----------------
    print("\n=== Independent check: bisection on the reduced equation ===")
    v2_b, n_b = bisection(reduced, 0.0, 10.0)
    v1_b = v2_b + R2 * K2 * v2_b**3
    print(f"Bisection on V2 in [0, 10] V, {n_b} halvings")
    print(f"V1 = {v1_b:.6f} V, V2 = {v2_b:.6f} V")
    print(f"Difference from Newton: dV1 = {abs(v1_b - v[0]):.2e} V, "
          f"dV2 = {abs(v2_b - v[1]):.2e} V")

    # ---------------- Power balance ----------------
    print("\n=== Power balance ===")
    i_s = (VS - v[0]) / R1
    p_source = VS * i_s
    p_r1 = (VS - v[0])**2 / R1
    p_r2 = (v[0] - v[1])**2 / R2
    p_n1 = K1 * v[0]**4
    p_n2 = K2 * v[1]**4
    p_diss = p_r1 + p_r2 + p_n1 + p_n2
    print(f"Source current: {i_s * 1e3:.6f} mA")
    print(f"Source power: {p_source * 1e3:.6f} mW")
    print(f"Dissipated: R1 {p_r1 * 1e3:.6f} mW, R2 {p_r2 * 1e3:.6f} mW, "
          f"NL1 {p_n1 * 1e3:.6f} mW, NL2 {p_n2 * 1e3:.6f} mW")
    print(f"Total dissipated: {p_diss * 1e3:.6f} mW")
    print(f"Difference: {abs(p_source - p_diss):.2e} W")

    # ---------------- Interpretation ----------------
    print("\n=== Interpretation ===")
    i_n1 = K1 * v[0]**3
    i_r2 = (v[0] - v[1]) / R2
    print(f"Current into NL1 (node 1 to ground): {i_n1 * 1e3:.2f} mA "
          f"of the {i_s * 1e3:.2f} mA source current ({i_n1 / i_s * 100:.1f} %)")
    print(f"Current through R2 to node 2: {i_r2 * 1e3:.2f} mA")
    print(f"V1 is {v[0] / VS * 100:.1f} % of the source voltage")
    print(f"R1 dissipates {p_r1 / p_source * 100:.1f} % of the source power; "
          f"NL1 {p_n1 / p_source * 100:.1f} %")

    # ---------------- Figure ----------------
    its = [h[0] for h in history]
    res = [h[3] for h in history]
    steps = [h[4] for h in history]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.semilogy(its, res, "o-", label="largest KCL residual max|f| [A]")
    ax.semilogy(its[1:], steps[1:], "s--", label="Newton step max|ΔV| [V]")
    ax.axhline(TOL_DV, color="grey", lw=0.8, ls=":", label="step tolerance 1e-9 V")
    ax.set_xlabel("Iteration (count)")
    ax.set_ylabel("Residual [A] / step [V] (log scale)")
    ax.set_title("Problem 7: Newton convergence from V1 = V2 = 1 V")
    ax.legend()
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG, dpi=150)
    plt.close(fig)
    print(f"\nFigure saved: figures/{FIG.name}")

    print(f"\nPython {sys.version.split()[0]}, NumPy {np.__version__}, "
          f"Matplotlib {matplotlib.__version__}")


if __name__ == "__main__":
    main()
