import sympy as sp

M, m1, m2, l1, l2, g = sp.symbols('M m1 m2 l1 l2 g', positive=True) #Constant Parameters
A = sp.Matrix([[0, 0, 0, 1, 0, 0],
              [0, 0, 0, 0, 1, 0],
              [0, 0, 0, 0, 0, 1],
              [0, -g*m1/M, -g*m2/M, 0, 0, 0],
              [0, g*(-M-m1)/(M*l1), -g*m2/(M*l1), 0, 0, 0],
              [0, -g*m1/(M*l2), g*(-M-m2)/(M*l2), 0, 0, 0]])
B = sp.Matrix([0, 0, 0, 1/M, 1/(M*l1), 1/(M*l2)])
K = sp.Matrix([[-556.3107973992, -1751.1874625357, -1142.2728405267, -1723.8605382721, 83.4605952494, 218.8692312744]])

closed_loop_matrix = sp.simplify(A+B@K)
eq = {M: 1000, m1: 100, m2: 100, l1: 20, l2:10, g:9.8}
closed_loop_matrix = sp.simplify(closed_loop_matrix.subs(eq))
print("\n==== Eigenvalues====")
ev = closed_loop_matrix.eigenvals()
print(ev)
print("\n==== LaTeX for Eigenvalues====")
print(sp.latex(ev, fold_func_brackets=True, mat_delim="["))