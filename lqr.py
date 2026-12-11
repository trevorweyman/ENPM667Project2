import numpy as np
from scipy.linalg import solve_continuous_are
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt
from scipy.optimize import differential_evolution
import sympy as sp

M, m1, m2, l1, l2, g = 1000.0, 100.0, 100.0, 20.0, 10.0, 9.8

# Note, because equilibrium puts all values at 0, delta values will be left as the actual value

r = 0.01
q1, q2, q3, q4, q5, q6 = 1000, 1000, 1000, 100, 100, 100

A = np.array([[0, 0, 0, 1, 0, 0],
              [0, 0, 0, 0, 1, 0],
              [0, 0, 0, 0, 0, 1],
              [0, -g*m1/M, -g*m2/M, 0, 0, 0],
              [0, g*(-M-m1)/(M*l1), -g*m2/(M*l1), 0, 0, 0],
              [0, -g*m1/(M*l2), g*(-M-m2)/(M*l2), 0, 0, 0]])
B = np.array([[0], [0], [0], [1/M], [1/(M*l1)], [1/(M*l2)]])

R = np.array([[r]])
Q = np.diag([q1, q2, q3, q4, q5, q6])

P = solve_continuous_are(A, B, Q, R)
K = np.linalg.solve(R, -B.T @ P)


def get_control_input(z):
    return float((K@z).item())

def linear_step(_, z):
    u = get_control_input(z)
    return A @ z + B.ravel() * u

def nonlinear_step(_, z):
    u = get_control_input(z)
    c1, c2, s1, s2 = np.cos(z[1]), np.cos(z[2]), np.sin(z[1]), np.sin(z[2])
    N = u - m1*g*c1*s1 - m1*l1*z[4]**2*s1 - m2*g*c2*s2-m2*l2*z[5]**2*s2
    W = M + m1*s1**2+m2*s2**2
    return [z[3], z[4], z[5], N/W, (N/W*c1-g*s1)/l1, (N/W*c2-g*s2)/l2]

def evaluate(large, seed):
    rng = np.random.default_rng(seed)
    t_span = (0, 100)
    # x, theta1, theta2, x_dot, theta1_dot, theta2_dot
    bound = 1.0 if large else 0.1
    z0 = rng.uniform(-bound, bound, size=6)
    print(z0)
    t_eval = np.linspace(0, 100, 10000)
    linear_sol = solve_ivp(linear_step, t_span, z0, t_eval=t_eval)
    nonlinear_sol = solve_ivp(nonlinear_step, t_span, z0, t_eval=t_eval)
    u_lin = (K @ linear_sol.y).ravel()
    u_nonlin = (K @ nonlinear_sol.y).ravel()
    fig, axes = plt.subplots(4, 1, figsize=(8, 7), sharex=True)
    axes[0].plot(nonlinear_sol.t, nonlinear_sol.y[0], color="black", linestyle="-", label="nonlinear")
    axes[0].plot(linear_sol.t, linear_sol.y[0], color="orange", linestyle="--", label="linear")
    axes[0].set_ylabel("x (m)")
    axes[0].grid(True)
    axes[1].plot(nonlinear_sol.t, nonlinear_sol.y[1], color="black", linestyle="-")
    axes[1].plot(linear_sol.t, linear_sol.y[1], color="orange", linestyle="--")
    axes[1].set_ylabel("theta 1 (rad)")
    axes[1].grid(True)
    axes[2].plot(nonlinear_sol.t, nonlinear_sol.y[2], color="black", linestyle="-")
    axes[2].plot(linear_sol.t, linear_sol.y[2], color="orange", linestyle="--")
    axes[2].set_ylabel("theta 2 (rad)")
    axes[2].grid(True)
    axes[3].plot(nonlinear_sol.t, u_nonlin, color="black", linestyle="-")
    axes[3].plot(linear_sol.t, u_lin, color="orange", linestyle="--")
    axes[3].set_xlabel("time (s)")
    axes[3].set_ylabel("force (N)")
    axes[3].grid(True)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=True)
    plt.tight_layout()
    if large:
        plt.savefig("lqr_large_error")
    else:
        plt.savefig("lqr_small_error")
    
def parameter_search():
    global Q, R, P, K

    z0_cases = [
        np.array([0.0, 0.25, -0.15, 0.0, 0.0, 0.0]),
        np.array([0.1, 0.1, 0.1, 0.0, 0.0, 0.0]),
        np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0]),
    ]
    bounds = [
        (-1, 4),  # q1: x
        (0, 5),   # q2: theta1
        (0, 5),   # q3: theta2
        (-1, 4),  # q4: x_dot
        (-1, 5),  # q5: theta1_dot
        (-1, 5),  # q6: theta2_dot
        (-4, 1),  # r: force penalty
    ]
    t_end = 100
    n_points = t_end*100
    t_eval = np.linspace(0, t_end, n_points)

    def objective(log_params):
        q_test = 10.0 ** np.asarray(log_params[:6], dtype=float)
        r_test = float(10.0 ** log_params[6])
        Q_test = np.diag(q_test)
        R_test = np.array([[r_test]], dtype=float)

        try:
            P_test = solve_continuous_are(A, B, Q_test, R_test)
            K_test = np.linalg.solve(R_test, -B.T @ P_test)
        except Exception:
            return 1e9

        globals()["K"] = K_test
        total_cost = 0.0

        for z0_case in z0_cases:
            try:
                sol = solve_ivp(
                    nonlinear_step,
                    (0, t_end),
                    z0_case,
                    t_eval=t_eval,
                )
            except Exception:
                return 1e9

            if not sol.success or sol.y.shape[1] != n_points:
                return 1e9

            u_values = (K_test @ sol.y).ravel()**2
            state_err = np.sum(sol.y**2, axis=0) * sol.t
            total_cost += float(np.mean(state_err) + np.mean(u_values)/1e5)
        return total_cost

    result = differential_evolution(
        objective,
        bounds,
        seed=1,
        polish=True,
    )

    best_q = 10.0 ** np.asarray(result.x[:6], dtype=float)
    best_r = float(10.0 ** result.x[6])
    Q = np.diag(best_q)
    R = np.array([[best_r]], dtype=float)
    P = solve_continuous_are(A, B, Q, R)
    K = np.linalg.solve(R, -B.T @ P)

    Q_sp = sp.Matrix(np.round(np.diag(best_q), 10))
    r_sp = sp.Float(np.round(best_r, 10), 10)
    K_sp = sp.Matrix(np.round(K, 10))
    print("\n==== Parameter Search Results (LaTeX) ====")
    print("Q:")
    print(sp.latex(Q_sp, fold_func_brackets=True, mat_delim="["))
    print("R:")
    print(sp.latex(r_sp, fold_func_brackets=True, mat_delim="["))
    print("K:")
    print(sp.latex(K_sp, fold_func_brackets=True, mat_delim="["))

parameter_search()
print("\n==== Random Z0 (Small) ====")
evaluate(False, 2)
print("\n==== Random Z0 (Large) ====")
evaluate(True, 3)
print()