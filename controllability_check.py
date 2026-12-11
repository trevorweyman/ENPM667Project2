import sympy as sp

M, m1, m2, l1, l2, g = sp.symbols('M m1 m2 l1 l2 g', positive=True) #Constant Parameters
A = sp.Matrix([[0, 0, 0, 1, 0, 0],
              [0, 0, 0, 0, 1, 0],
              [0, 0, 0, 0, 0, 1],
              [0, -g*m1/M, -g*m2/M, 0, 0, 0],
              [0, g*(-M-m1)/(M*l1), -g*m2/(M*l1), 0, 0, 0],
              [0, -g*m1/(M*l2), g*(-M-m2)/(M*l2), 0, 0, 0]])
B = sp.Matrix([0, 0, 0, 1/M, 1/(M*l1), 1/(M*l2)])

controllability_matrix = sp.simplify(sp.Matrix.hstack(*(A**i * B for i in range(6))))
eq = {M: 1000, m1: 100, m2: 100, l1: 20, l2:10, g:9.8}
controllability_matrix = sp.simplify(controllability_matrix.subs(eq))
print("\n==== Controllability Matrix ====")
sp.pprint(controllability_matrix)
print("\n==== LaTeX for Controllability Matrix ====")
print(sp.latex(controllability_matrix.evalf(10), fold_func_brackets=True, mat_delim="["))
print("\n==== Rank of Controllability Matrix ====")
print(controllability_matrix.rank())
print()