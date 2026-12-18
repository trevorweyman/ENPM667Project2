# Running Code
### Component 1, Part B 
To obtain the A and B matricies of the linearized system, run
```
python jacobian_linearization.py
```

### Component 1, Part C
To obtain the determinant of the symbolic controllability matrix, run
```
python controllability_determinant.py
```

### Component 1, Part D
To obtain the controllability matrix with selected values substituted and its rank, run
```
python controllability_check.py
```
To run the parameter search and simulate the LQR controller, run
```
python lqr.py
```
To check the eigenvalues of the closed loop system, run
```
python closed_loop_eigenvalues.py
```

### Component 2, Part E
To check the observability of the system, run
```
python observability_check.py
```
### Component 2, Part F
To obtain and simulate the Luenberger Observer for each output, run
```
python observers.py
```
### Component 2, Part G
To simulate the LQG controller, run
```
python lqg.py
```

# Requirements
The dependenices used for this project are listed in requirements.txt.
It should be possible to install all dependencies with
```
pip install sympy
pip install numpy
pip install scipy
pip install matplotlib
```