import numpy as np
from scipy.integrate import solve_ivp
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

n = A.shape[0]

#Choose only the x position of the cart as the 'smallest' output vector that makes the system observable.
C= np.array([[1, 0, 0, 0, 0, 0]], dtype=float)

#Corresponding L matrix for the chosen observer
L = np.array([[4.697801], [-0.639234], [-5.909352], [8.752599], [4.328288], [-1.479198]])

#K matrix from the LQR controller design
K = np.array([[-556.3107973992, -1751.1874625357, -1142.2728405267, -1723.8605382721, 83.4605952494, 218.8692312744]])

def get_control_input(zhat):
    return float((K@zhat).item())

def linear_step(z, u):
    return A @ z + B.ravel() * u

def nonlinear_step(z, u):
    c1, c2, s1, s2 = np.cos(z[1]), np.cos(z[2]), np.sin(z[1]), np.sin(z[2])
    N = u - m1*g*c1*s1 - m1*l1*z[4]**2*s1 - m2*g*c2*s2-m2*l2*z[5]**2*s2
    W = M + m1*s1**2+m2*s2**2
    return np.array([z[3], z[4], z[5], N/W, (N/W*c1-g*s1)/l1, (N/W*c2-g*s2)/l2])

def estimator(zhat, u, y):
    return A @ zhat + B.ravel() * u + L @ (y - C @ zhat)

def consolidated_state(t, z, linearity):
    x, xhat = z[:n], z[n:]
    u = get_control_input(xhat)
    y = C @ x
    return np.concatenate([linearity(x, u), estimator(xhat, u, y)])



def evaluate(large, seed):
    rng = np.random.default_rng(seed)
    t_span = (0, 100)
    # x, theta1, theta2, x_dot, theta1_dot, theta2_dot
    bound = 1.0 if large else 0.1
    
    z0 = rng.uniform(-bound, bound, size=6)
    zhat0 = np.zeros(n) 
    print(f"Initial state: {z0}, Initial estimate: {zhat0}")
    
    t_eval = np.linspace(0, 100, 10000)
    nonlinear_sol = solve_ivp(consolidated_state, t_span, np.concatenate([z0, zhat0]), t_eval=t_eval, args=(nonlinear_step,))
    
    u_nonlin = (K @ nonlinear_sol.y[n:]).ravel()
    
    fig, axes = plt.subplots(4, 1, figsize=(8, 7), sharex=True)
    axes[0].plot(nonlinear_sol.t, nonlinear_sol.y[0], color="black", linestyle="-", label="nonlinear true")
    axes[0].plot(nonlinear_sol.t, nonlinear_sol.y[n], color="red", linestyle="--", label="nonlinear estimate")
    axes[0].set_ylabel("x (m)")
    axes[0].grid(True)

    axes[1].plot(nonlinear_sol.t, nonlinear_sol.y[1], color="black", linestyle="-")
    axes[1].plot(nonlinear_sol.t, nonlinear_sol.y[n+1], color="red", linestyle="--")
    axes[1].set_ylabel("theta 1 (rad)")
    axes[1].grid(True)

    axes[2].plot(nonlinear_sol.t, nonlinear_sol.y[2], color="black", linestyle="-")
    axes[2].plot(nonlinear_sol.t, nonlinear_sol.y[n+2], color="red", linestyle="--")
    axes[2].set_ylabel("theta 2 (rad)")
    axes[2].grid(True)

    axes[3].plot(nonlinear_sol.t, u_nonlin, color="green", linestyle="-", label="control input")
    axes[3].set_xlabel("time (s)")
    axes[3].set_ylabel("force (N)")
    axes[3].grid(True)
    handles, labels = axes[0].get_legend_handles_labels()
    handles2, labels2 = axes[3].get_legend_handles_labels()
    handles.extend(handles2)
    labels.extend(labels2)
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=True)
    plt.tight_layout()
    if large:
        plt.savefig("lqg_large_error")
    else:
        plt.savefig("lqg_small_error")

print("\n==== Random Z0 (Small) ====")
evaluate(False, 4)
print("\n==== Random Z0 (Large) ====")
evaluate(True, 5)
print()