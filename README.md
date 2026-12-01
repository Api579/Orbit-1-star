*1 Orbit 3 Methods: Newtonian, Lagrangian, Hamiltonian*
-

*Simulation of 1 planet orbiting 1 star 3 times, with Newtonian, Lagrangian, Hamilton formulations.*

**Setup**
- Python (NumPy, Matplotlib,SciPy)

**Learning resources used for background knowledge**

- David Tong, Dynamics and Relativity, lecture notes
- David Tong, Classical Dynamics, lecture notes
- MIT OCW 18.03 | Spring 2010 | Undergraduate, differential equations
- MIT OCW 18.02SC | Fall 2010 | Undergraduate, multivariable calculus
- Jake Vanderplus Matplotlib Animation tutorial
- NASA NSSDC Sun Fact Sheet (Sun and Earth masses)

**Stage 1 Results: Newtonian**

![Stage 1 plots](images/stage1_plots.png)

The Earth going around the Sun for 10 years, simulated two ways:
- The simple method (Euler) slowly lets the Earth spiral away.
- While the better method (RK2) keeps it on the same circle, like the real Earth.

![Orbit animation](images/stage1_animation.png)

A png of animation of the Earth (blue) circling the Sun (orange).

![dt test](images/stage1_dt_test.png)

Making the time steps smaller makes both methods more accurate, but the better method improves much faster.


