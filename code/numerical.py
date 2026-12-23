"""EEE213 term project, numerical page: problem 7, non-linear resistor network.

Run from the repository folder:
    python code/numerical.py

Two node voltages V1, V2; DC source Vs through R1 to node 1, R2 between the nodes,
a cubic non-linear resistor I = K*V^3 from each node to ground.
Solved with multivariable Newton-Raphson; checked by bisection on one reduced
equation, by a finite-difference Jacobian, by a power balance and by other starting
values. A sweep of the source voltage shows the limiting behaviour.
All quantities in SI units: V, A, ohm, A/V^3.
Prints every number shown on the numerical page and saves it to
results/numerical_output.txt; saves figures/newton_convergence.png and
figures/source_sweep.png.
"""
from pathlib import Path
import sys

import numpy as np
import matplotlib

sys.path.insert(0, str(Path(__file__).resolve().parent))
import style as S  # noqa: E402

plt = S.use()
ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "figures" / "newton_convergence.png"
FIG_SWEEP = ROOT / "figures" / "source_sweep.png"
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
OTHER_STARTS = [(0, 0), (10, 10), (10, 0), (-10, 10), (100, 100)]   # further starting values [V]
SWEEP = np.linspace(0, 50, 101)  # source voltages of the sweep [V]


def f(v, vs=VS):
    """KCL residuals at node 1 and node 2 for the source voltage vs, in A."""
    v1, v2 = v
    return np.array([
        (v1 - vs) / R1 + K1 * v1**3 + (v1 - v2) / R2,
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


def newton(v0, vs=VS, tol=TOL_DV, tol_f=TOL_F, max_iter=MAX_ITER):
    """Multivariable Newton-Raphson. Returns (v, history, converged).

    history rows: (iteration, V1, V2, largest |f| [A], max |dV| [V]).
    """
    v = np.array(v0, dtype=float)
    history = [(0, v[0], v[1], float(np.max(np.abs(f(v, vs)))), float("nan"))]
    for it in range(1, max_iter + 1):
        dv = np.linalg.solve(jacobian(v), -f(v, vs))
        v = v + dv
        step = float(np.max(np.abs(dv)))
        history.append((it, v[0], v[1], float(np.max(np.abs(f(v, vs)))), step))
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

    # ---------------- Other starting values ----------------
    print("\n=== Other starting values ===")
    for start in OTHER_STARTS:
        w, h, ok = newton(start)
        print(f"Start V1 = {start[0]:>4} V, V2 = {start[1]:>4} V: "
              + (f"{h[-1][0]:>2} iterations, V1 = {w[0]:.6f} V, V2 = {w[1]:.6f} V, "
                 f"largest difference {np.max(np.abs(w - v)):.1e} V" if ok else "NOT converged"))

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

    # ---------------- Source sweep ----------------
    print("\n=== Source sweep: how well is V1 limited? ===")
    sweep, w = [], np.array([0.0, 0.0])
    for vs in SWEEP:                      # each solution is the start of the next one
        w, _, ok = newton(w, vs=vs)
        if not ok:
            sys.exit(f"Newton did not converge at Vs = {vs} V")
        sweep.append(w)
    sweep = np.array(sweep)
    for vs in (5, 10, 20, 50):
        a = sweep[np.argmin(np.abs(SWEEP - vs))]
        print(f"Vs = {vs:>2} V: V1 = {a[0]:.3f} V ({a[0] / vs * 100:.1f} % of Vs), V2 = {a[1]:.3f} V")
    slope = np.linalg.solve(jacobian(v), np.array([1 / R1, 0.0]))[0]
    print(f"Slope dV1/dVs at Vs = {VS:.0f} V: {slope:.4f} V/V, i.e. 1 V more at the source raises V1 by "
          f"{slope * 1e3:.0f} mV")

    # ---------------- Figures ----------------
    its = [h[0] for h in history]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.semilogy(its, [h[3] for h in history], "o-", color=S.INK, label="largest KCL residual max|f| (A)")
    ax.semilogy(its[1:], [h[4] for h in history[1:]], "s-", color=S.GOLD, label="Newton step max|ΔV| (V)")
    ax.axhline(TOL_DV, color=S.INK, lw=1, ls=":", label="step tolerance 1e-9 V")
    ax.axhline(TOL_F, color=S.GREY, lw=1, ls="--", label="residual tolerance 1e-12 A")
    ax.set_xlabel("Iteration (count)")
    ax.set_ylabel("Residual (A) / step (V), log scale")
    ax.set_title("Four slow iterations, then quadratic convergence")
    ax.legend(loc="lower left")
    S.save(fig, FIG)

    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.plot(SWEEP, SWEEP, color=S.GREY, ls="--", lw=1.5, label="V1 without the cubic elements (= Vs)")
    ax.plot(SWEEP, sweep[:, 0], color=S.GOLD, label="V1")
    ax.plot(SWEEP, sweep[:, 1], color=S.INK, label="V2")
    ax.plot([VS], [v[0]], "o", color=S.GOLD, mec=S.INK, ms=8)
    ax.annotate(f"this problem: {v[0]:.2f} V", (VS, v[0]), (VS + 3, v[0] + 3.2), fontsize=9,
                arrowprops={"arrowstyle": "-", "color": S.INK, "lw": 0.8})
    ax.set_xlim(0, 50)
    ax.set_ylim(0, 12)
    ax.set_xlabel("Source voltage Vs (V)")
    ax.set_ylabel("Node voltage (V)")
    ax.set_title("The node voltages rise far more slowly than the source")
    ax.legend(loc="upper right")
    S.save(fig, FIG_SWEEP)
    print(f"\nFigures saved: figures/{FIG.name}, figures/{FIG_SWEEP.name}")

    print(f"\nPython {sys.version.split()[0]}, NumPy {np.__version__}, "
          f"Matplotlib {matplotlib.__version__}")


if __name__ == "__main__":
    main()
