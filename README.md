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

![Stage 1 plots](Screenshot1.png)

The Earth going around the Sun for 10 years, simulated two ways:
- The simple method (Euler) slowly lets the Earth spiral away.
- While the better method (RK2) keeps it on the same circle, like the real Earth.

![Orbit animation](Screenshot2.png)

A png of animation of the Earth (blue) circling the Sun (orange).

**Stage 2 Results: Lagrangian**

![Newton vs Lagrange](LangrangeVnewton.png)

The same orbit worked out a second way, using energy instead of forces:
- Both methods trace the same oval path.
- The Lagrangian method reveals a quantity that never changes: angular momentum.

![Lagrange output](Lagrange1.png)

The tiny gap between the two methods shrinks each time the time steps get smaller, so it is just rounding, not different physics.

**Stage 3 Results: Hamiltonian**

![Hamilton plots](Hamilton1.png)

A third way, using position and momentum:
- It gives the same orbit again.
- Angular momentum stays perfectly fixed.
- The right plot is a "phase space" map: each loop is one orbit, and the circular orbit is a single dot because its distance from the Sun never changes.

![Hamilton output](Hamilton2.png)

Hamilton and Lagrange agree closely, energy barely changes, and angular momentum does not change at all.

![dt test](Screenshot3.png)

Making the time steps smaller makes both methods more accurate, but the better method improves much faster.


