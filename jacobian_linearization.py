import sympy as sp

# Define all variables as sp symbols
x, th1, th2, xd, w1, w2, F = sp.symbols('x theta1 theta2 xdot thetadot1 thetadot2 F') #Variables
M, m1, m2, l1, l2, g = sp.symbols('M m1 m2 l1 l2 g', positive=True) #Constant Parameters
z = sp.Matrix([x, th1, th2, xd, w1, w2]) #State vector

# Non-linear state representation
N = F - m1*sp.sin(th1)*(g*sp.cos(th1) + l1*w1**2) - m2*sp.sin(th2)*(g*sp.cos(th2) + l2*w2**2)
W = M + m1*sp.sin(th1)**2 + m2*sp.sin(th2)**2
f = sp.Matrix([xd, w1, w2,
               (N/W),
               ((N/W)*sp.cos(th1) - g*sp.sin(th1))/l1,
               ((N/W)*sp.cos(th2) - g*sp.sin(th2))/l2])

# Jacobian Calculation
A_sym = f.jacobian(z)
B_sym = f.diff(F)

# Evaluate at the specified equilibrium
eq = {x: 0, th1: 0, th2: 0, xd: 0, w1: 0, w2: 0, F: 0}
A = sp.simplify(A_sym.subs(eq))
B = sp.simplify(B_sym.subs(eq))
print("\n==== A Matrix of Linearized System ====")
sp.pprint(A)
print("\n==== LaTeX for A Matrix of Linearized System ====")
print(sp.latex(A, fold_func_brackets=True, mat_delim="["))
print("\n==== B Matrix of Linearized System ====")
sp.pprint(B)
print("\n==== LaTeX for B Matrix of Linearized System ====")
print(sp.latex(B, fold_func_brackets=True, mat_delim="["))
print()