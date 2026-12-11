import sympy as sp

M, m1, m2, l1, l2, g, r = sp.symbols('M m1 m2 l1 l2 g r', positive=True)
q = sp.symbols('q1:7', positive=True)

A = sp.Matrix([[0,0,0,1,0,0],[0,0,0,0,1,0],[0,0,0,0,0,1],
               [0,-g*m1/M,-g*m2/M,0,0,0],
               [0,-g*(M+m1)/(M*l1),-g*m2/(M*l1),0,0,0],
               [0,-g*m1/(M*l2),-g*(M+m2)/(M*l2),0,0,0]])
B = sp.Matrix([0,0,0,1/M,1/(M*l1),1/(M*l2)])
Q = sp.diag(*q)

# Symmetric symbolic P (21 unknowns)
P = sp.Matrix(6, 6, lambda i, j: sp.Symbol(f'p{min(i,j)+1}{max(i,j)+1}'))

CARE = A.T*P + P*A - (P*B*B.T*P)/r + Q   # 6x6 matrix of quadratic equations
K = (B.T*P)/r                             # symbolic gain in terms of P
sp.pprint(K)