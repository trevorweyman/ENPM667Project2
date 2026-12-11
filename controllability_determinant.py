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
print("\n==== Determinant of Controllability Matrix ====")
print(sp.det(controllability_matrix))
print()