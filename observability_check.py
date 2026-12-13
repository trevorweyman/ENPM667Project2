import sympy as sp

M, m1, m2, l1, l2, g = sp.symbols('M m1 m2 l1 l2 g', positive=True) #Constant Parameters
A = sp.Matrix([[0, 0, 0, 1, 0, 0],
              [0, 0, 0, 0, 1, 0],
              [0, 0, 0, 0, 0, 1],
              [0, -g*m1/M, -g*m2/M, 0, 0, 0],
              [0, g*(-M-m1)/(M*l1), -g*m2/(M*l1), 0, 0, 0],
              [0, -g*m1/(M*l2), g*(-M-m2)/(M*l2), 0, 0, 0]])

eq = {M: 1000, m1: 100, m2: 100, l1: 20, l2:10, g:9.8}
A = sp.simplify(A.subs(eq))

C_x = sp.Matrix([[1, 0, 0, 0, 0, 0]])
C_th1_th2 = sp.Matrix([[0, 1, 0, 0, 0, 0],
                       [0, 0, 1, 0, 0, 0]])
C_x_th2 = sp.Matrix([[1, 0, 0, 0, 0, 0],
                     [0, 0, 1, 0, 0, 0]])
C_x_th1_th2 = sp.Matrix([[1, 0, 0, 0, 0, 0],
                         [0, 1, 0, 0, 0, 0],
                         [0, 0, 1, 0, 0, 0]])
AT = A.T
def check_observability(AT, CT):
    controllability_matrix = sp.simplify(sp.Matrix.hstack(*(AT**i * CT for i in range(6))))
    rank = controllability_matrix.rank()
    if rank == 6:
        print(f"observable (rank {rank})")
    else:
        print (f"not observable (rank {rank})")
        
print("\n==== Observability ====")
print("x:")
check_observability(AT, C_x.T)
print("theta1, theta2:")
check_observability(AT, C_th1_th2.T)
print("x, theta2:")
check_observability(AT, C_x_th2.T)
print("x, theta1, theta2:")
check_observability(AT, C_x_th1_th2.T)