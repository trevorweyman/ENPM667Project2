import os
import warnings
import numpy as np
from scipy.integrate import solve_ivp
from scipy.signal import place_poles
import matplotlib.pyplot as plt
import sympy as sp

M, m1, m2, l1, l2, g = 1000.0, 100.0, 100.0, 20.0, 10.0, 9.8

A = np.array([[0, 0, 0, 1, 0, 0],
              [0, 0, 0, 0, 1, 0],
              [0, 0, 0, 0, 0, 1],
              [0, -g*m1/M, -g*m2/M, 0, 0, 0],
              [0, g*(-M-m1)/(M*l1), -g*m2/(M*l1), 0, 0, 0],
              [0, -g*m1/(M*l2), g*(-M-m2)/(M*l2), 0, 0, 0]])
B = np.array([[0], [0], [0], [1/M], [1/(M*l1)], [1/(M*l2)]])
AT = A.T
K = np.array([[-556.3107973992, -1751.1874625357, -1142.2728405267,
               -1723.8605382721, 83.4605952494, 218.8692312744]])

Cs = {
    "x":                 np.array([[1, 0, 0, 0, 0, 0]], float),
    "x, theta2":         np.array([[1, 0, 0, 0, 0, 0], [0, 0, 1, 0, 0, 0]], float),
    "x, theta1, theta2": np.array([[1, 0, 0, 0, 0, 0], [0, 1, 0, 0, 0, 0],
                                   [0, 0, 1, 0, 0, 0]], float),
}

C = Cs["x"]
L = np.zeros((6, 1))
step_input = 1.0

cl_ev = np.linalg.eigvals(A + B @ K)
cl_ev = np.where(np.abs(cl_ev.imag) < 1e-9, cl_ev.real, cl_ev)

def get_L(C_mat, delta):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        return place_poles(AT, C_mat.T, cl_ev - delta).gain_matrix.T

def linear_step(_, s):
    z, zh = s[:6], s[6:]
    u = step_input
    y = C @ z
    dz = A @ z + B.ravel() * u
    dzh = A @ zh + B.ravel() * u + L @ (y - C @ zh)
    return np.concatenate([dz, dzh])

def nonlinear_step(_, s):
    z, zh = s[:6], s[6:]
    u = step_input
    y = C @ z
    c1, c2, s1, s2 = np.cos(z[1]), np.cos(z[2]), np.sin(z[1]), np.sin(z[2])
    N = u - m1*g*c1*s1 - m1*l1*z[4]**2*s1 - m2*g*c2*s2 - m2*l2*z[5]**2*s2
    W = M + m1*s1**2 + m2*s2**2
    dz = np.array([z[3], z[4], z[5], N/W, (N/W*c1 - g*s1)/l1, (N/W*c2 - g*s2)/l2])
    dzh = A @ zh + B.ravel() * u + L @ (y - C @ zh)
    return np.concatenate([dz, dzh])

def evaluate(output_name, delta, large, seed, zero=False):
    global C, L, step_input
    C = Cs[output_name]
    L = get_L(C, delta)

    out_dir = os.path.join("observer", output_name.replace(", ", "_"))
    os.makedirs(out_dir, exist_ok=True)

    if zero:
        z0 = np.zeros(6)
        steps = [1.0]
        scale_tag = "zero"
    else:
        rng = np.random.default_rng(seed)
        bound = 1.0 if large else 0.1
        z0 = rng.uniform(-bound, bound, size=6)
        print(f"z0: {z0}")
        steps = [0.0]
        scale_tag = "large" if large else "small"
    t_span = (0, 30)
    t_eval = np.linspace(0, 30, 3000)

    for step in steps:
        step_input = step
        s0 = np.concatenate([z0, np.zeros(6)])
        lin = solve_ivp(linear_step, t_span, s0, t_eval=t_eval)
        nl = solve_ivp(nonlinear_step, t_span, s0, t_eval=t_eval)
        names = ["x (m)", r"$\theta_1$ (rad)", r"$\theta_2$ (rad)",
                 r"$\dot{x}$ (m/s)", r"$\dot{\theta}_1$ (rad/s)", r"$\dot{\theta}_2$ (rad/s)"]
        fig, axes = plt.subplots(3, 2, figsize=(12, 10), sharex=True)
        for i in range(6):
            ax = axes.flat[i]
            ax.plot(nl.t, nl.y[i], color="red", linestyle=(0, (3, 3)), linewidth=1.8,
                    label="Nonlinear (true)", zorder=2)
            ax.plot(lin.t, lin.y[i], color="dodgerblue", linestyle=(3, (3, 3)), linewidth=1.8,
                    label="Linear (true)", zorder=2)
            ax.plot(nl.t, nl.y[6+i], color="maroon", linestyle="-", linewidth=0.8,
                    label="Nonlinear (estimate)", zorder=3)
            ax.plot(lin.t, lin.y[6+i], color="navy", linestyle="-", linewidth=0.8,
                    label="Linear (estimate)", zorder=3)
            ax.set_ylabel(names[i])
            ax.grid(True)
        for ax in axes[-1]:
            ax.set_xlabel("Time (s)")
        handles, lab = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, lab, loc="upper center", ncol=4, frameon=True)
        fig.suptitle(f"Observer, y = ({output_name}), delta = {delta:.1f}, {scale_tag}, step = {int(step)}", y=0.995)
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, f"{scale_tag}_step{int(step)}.png"))
        plt.close(fig)

def parameter_search(C_mat):
    deltas = np.round(np.arange(0.1, 5, 0.1), 1)
    global C, L, step_input
    C = C_mat
    cases = [
        (np.array([0.0, 0.25, -0.15, 0.0, 0.0, 0.0]), 0),
        (np.array([0.1, 0.1, 0.1, 0.0, 0.0, 0.0]), 0),
        (np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0]), 0),
        (np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0]), 1)]
    best = None
    for d in deltas:
        try:
            L = get_L(C_mat, d)
            total = 0.0
            for z0, step in cases:
                step_input = step
                s0 = np.concatenate([z0, np.zeros(6)])
                solution = solve_ivp(nonlinear_step, (0, 30), s0, t_eval=np.linspace(0, 30, 1500))
                error = np.linalg.norm(solution.y[:6] - solution.y[6:], axis=0)
                total += float(np.sum(error))
            total += 1 * float(np.abs(L).max())
        except Exception:
            continue
        if best is None or total < best[0]:
            best = (total, float(d))
    if best is None:
        raise RuntimeError("place_poles failed for every delta")
    print(f"best delta={best[1]}")
    return best[1]

for name, C_mat in Cs.items():
    best_delta = parameter_search(C_mat)
    print(f"\n=== {name} ===")
    print(f"delta: {best_delta}")

    L_final = get_L(C_mat, best_delta)
    print("LaTeX for L:")
    print(sp.latex(sp.Matrix(np.round(L_final, 6)), mat_delim="["))

    evaluate(name, best_delta, False, 2)
    evaluate(name, best_delta, True, 3)
    evaluate(name, best_delta, False, 0, zero=True)