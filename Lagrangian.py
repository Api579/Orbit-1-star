import matplotlib.pyplot as plt
import numpy as np
import scipy.constants as const

from Orbital import Star, planet, rk2_step, run, M_SUN, M_EARTH, AU, YEAR

# Stage 2: same orbit, Lagrangian formulation, polar coordinates (r, theta)
# motion stays in a plane (Stage 1: z stays 0), angular momentum conserved in central potential, Tong, Dynamics & Relativity 2.2.2
# so 2 coordinates enough: r, theta in the x-y plane



def lagrangian(state, star, mass):
    r, theta, r_dot, theta_dot = state
    kinetic_value = 0.5 * mass * (r_dot**2 + (r**2) * (theta_dot**2)) #v^2 in polar = r_dot^2 + r^2 theta_dot^2, Tong, Dynamics & Relativity 4.1
    potential_value = -(const.G * star.mass * mass)/r # mass x Star.potential
    lagrangian_value = kinetic_value - potential_value # L = T - V, Tong, Classical Dynamics 2.1 eq (2.27)
    return lagrangian_value


# Euler-Lagrange: d/dt(dL/dq_dot) - dL/dq = 0, Tong, Classical Dynamics 2.1 eq (2.33)
# r:     d/dt(m r_dot) - (m r theta_dot^2 - G M m / r^2) = 0  ->  r_ddot = r theta_dot^2 - G M / r^2
# theta: d/dt(m r^2 theta_dot) - 0 = 0                         ->  m r^2 theta_dot = constant (L has no theta)
#        expand: 2 r r_dot theta_dot + r^2 theta_ddot = 0      ->  theta_ddot = -2 r_dot theta_dot / r
# m cancels in both, same as Stage 1

def lagrange_derivatives(state, star): #d(state)/dt, state = [r, theta, r_dot, theta_dot]
    r, theta, r_dot, theta_dot = state
    r_ddot = r * theta_dot**2 - (const.G * star.mass)/(r**2) #Euler-Lagrange for r
    theta_ddot = -2 * r_dot * theta_dot / r #Euler-Lagrange for theta
    return np.array([r_dot, theta_dot, r_ddot, theta_ddot])


def rk2_step_general(state, dt, star, derivative_function): #same RK2 as Orbital.py, any derivative function
    slope_start = derivative_function(state, star) #slope at start of Euler strut
    strut_end = state + slope_start * dt #end of Euler strut
    slope_end = derivative_function(strut_end, star) #poll slope at end of strut
    average_slope = (slope_start + slope_end)/2 #MIT OCW 18.03 Spring 2010 Class 2 [4]
    new_state = state + average_slope * dt
    return new_state


def run_polar(state0, star, dt, number_of_steps, derivative_function):
    time = np.zeros(number_of_steps + 1) #s
    states = np.zeros((number_of_steps + 1, 4)) #[r, theta, r_dot, theta_dot] per step
    state = np.array(state0, dtype=float)
    states[0] = state
    for i in range(1, number_of_steps + 1):
        state = rk2_step_general(state, dt, star, derivative_function)
        time[i] = time[i-1] + dt
        states[i] = state
    return time, states


def polar_to_xy(r, theta):
    x = r * np.cos(theta)
    y = r * np.sin(theta)
    return x, y


def polar_energy(states, star, mass): #T + V, Tong, Classical Dynamics 1.2.3 eq (1.10), should stay constant
    r, theta, r_dot, theta_dot = states[:, 0], states[:, 1], states[:, 2], states[:, 3]
    kinetic_value = 0.5 * mass * (r_dot**2 + (r**2) * (theta_dot**2))
    potential_value = -(const.G * star.mass * mass)/r
    return kinetic_value + potential_value


def polar_angular_momentum(states, mass): #m r^2 theta_dot, conserved since L has no theta, Tong, Classical Dynamics 2.4 (Noether: rotation symmetry)
    r, theta_dot = states[:, 0], states[:, 3]
    return mass * (r**2) * theta_dot


def cartesian_angular_momentum(states, mass): #|m r x v| from Stage 1 states, Tong, Dynamics & Relativity 2.2.2
    position = states[:, 0:3]
    velocity = states[:, 3:6]
    return mass * np.linalg.norm(np.cross(position, velocity), axis=1)



if __name__ == "__main__":
    sun = Star(M_SUN)

    R0 = 1.0 * AU
    v_circular = np.sqrt(const.G * M_SUN / R0) #Tong, Dynamics & Relativity 4.1
    v0 = 0.8 * v_circular #slower than circular -> ellipse, harder test than a circle
    T_circular = 2 * np.pi * R0 / v_circular

    dt = T_circular / 1000
    number_of_steps = int(5 * T_circular / dt) #5 circular-orbit periods

    #Lagrange: start at r = R0, theta = 0, moving sideways only
    lagrange_state0 = [R0, 0.0, 0.0, v0 / R0] #r_dot = 0, theta_dot = v/r
    time, lagrange_states = run_polar(lagrange_state0, sun, dt, number_of_steps, lagrange_derivatives)
    x_lagrange, y_lagrange = polar_to_xy(lagrange_states[:, 0], lagrange_states[:, 1])

    #Newton (Stage 1) with the same start, same RK2, same dt
    earth = planet(M_EARTH, (R0, 0, 0), (0, v0, 0))
    time_newton, newton_states, newton_energy = run(rk2_step, earth, sun, dt, number_of_steps)

    difference = np.sqrt((x_lagrange - newton_states[:, 0])**2 + (y_lagrange - newton_states[:, 1])**2) #m

    lagrange_energy = polar_energy(lagrange_states, sun, M_EARTH)
    lagrange_l = polar_angular_momentum(lagrange_states, M_EARTH)
    newton_l = cartesian_angular_momentum(newton_states, M_EARTH)

    print("max distance between Newton and Lagrange orbits:", difference.max()/AU, "AU")
    print("Lagrange relative energy error:", abs(lagrange_energy[-1] - lagrange_energy[0])/abs(lagrange_energy[0]))
    print("Lagrange relative angular momentum error:", abs(lagrange_l[-1] - lagrange_l[0])/abs(lagrange_l[0]))
    print("Newton relative angular momentum error:", abs(newton_l[-1] - newton_l[0])/abs(newton_l[0]))

    #is the difference physics or numerical error? halve dt, numerical error should shrink, physics would not
    for divisor in [1000, 2000, 4000]:
        dt_test = T_circular / divisor
        steps_test = int(5 * T_circular / dt_test)
        time_test, lagrange_test = run_polar(lagrange_state0, sun, dt_test, steps_test, lagrange_derivatives)
        x_test, y_test = polar_to_xy(lagrange_test[:, 0], lagrange_test[:, 1])
        earth_test = planet(M_EARTH, (R0, 0, 0), (0, v0, 0))
        time_test, newton_test, energy_test = run(rk2_step, earth_test, sun, dt_test, steps_test)
        difference_test = np.sqrt((x_test - newton_test[:, 0])**2 + (y_test - newton_test[:, 1])**2)
        print("dt = T/" + str(divisor), "max Newton-Lagrange distance =", difference_test.max()/AU, "AU")

    figure = plt.figure(figsize=(14, 4.5))

    orbit_axis = figure.add_subplot(1, 3, 1) #both orbits on top of each other
    orbit_axis.plot(newton_states[:, 0]/AU, newton_states[:, 1]/AU, lw=4, alpha=0.4, label="Newton (x, y)")
    orbit_axis.plot(x_lagrange/AU, y_lagrange/AU, "--", lw=1, color="black", label="Lagrange (r, theta)")
    orbit_axis.plot(0, 0, "o", color="orange", label="Star")
    orbit_axis.set_aspect("equal")
    orbit_axis.set_xlabel("x (AU)")
    orbit_axis.set_ylabel("y (AU)")
    orbit_axis.set_title("Same orbit, two methods")
    orbit_axis.legend(loc="upper right")

    difference_axis = figure.add_subplot(1, 3, 2) #how far apart
    difference_axis.plot(time/YEAR, difference/AU)
    difference_axis.set_xlabel("t (years)")
    difference_axis.set_ylabel("distance apart (AU)")
    difference_axis.set_title("Newton vs Lagrange difference")

    momentum_axis = figure.add_subplot(1, 3, 3) #conserved quantity found from Lagrangian
    momentum_axis.plot(time/YEAR, (newton_l - newton_l[0])/newton_l[0], label="Newton |m r x v|")
    momentum_axis.plot(time/YEAR, (lagrange_l - lagrange_l[0])/lagrange_l[0], "--", label="Lagrange m r^2 theta_dot")
    momentum_axis.set_xlabel("t (years)")
    momentum_axis.set_ylabel("(l - l0)/l0")
    momentum_axis.set_title("Angular momentum")
    momentum_axis.legend()

    figure.tight_layout()
    plt.show()
