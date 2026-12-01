import matplotlib.pyplot as plt
import numpy as np
import scipy.constants as const

from Orbital import Star, M_SUN, M_EARTH, AU, YEAR
from Lagrangian import rk2_step_general, run_polar, polar_to_xy, lagrange_derivatives

# Stage 3: same orbit, Hamiltonian formulation, coordinates (r, theta) and momenta (p_r, p_theta)
#
# momenta p = dL/dq_dot, Tong, Classical Dynamics 4.1.1 eq (4.269)
#   L = 1/2 m (r_dot^2 + r^2 theta_dot^2) + G M m / r   (Lagrangian.py)
#   p_r     = m r_dot
#   p_theta = m r^2 theta_dot   (= angular momentum from Stage 2)
#
# Legendre transform H = sum p q_dot - L, Tong, Classical Dynamics 4.1.1 eq (4.278)
#   H = p_r^2/(2m) + p_theta^2/(2 m r^2) - G M m / r
#
# Hamilton's equations q_dot = dH/dp, p_dot = -dH/dq, Tong, Classical Dynamics 4.1.2 eq (4.282, 4.283)
#   r_dot       =  p_r / m
#   theta_dot   =  p_theta / (m r^2)
#   p_r_dot     =  p_theta^2/(m r^3) - G M m / r^2
#   p_theta_dot =  0   (H has no theta)
#
# here mass does NOT cancel, momenta carry it, so planet mass is needed



def hamiltonian(state, star, mass): #H(r, theta, p_r, p_theta)
    r, theta, p_r, p_theta = state
    hamiltonian_value = p_r**2/(2*mass) + p_theta**2/(2*mass*r**2) - (const.G * star.mass * mass)/r
    return hamiltonian_value


def make_hamilton_derivatives(mass): #returns d(state)/dt function with planet mass inside
    def hamilton_derivatives(state, star): #state = [r, theta, p_r, p_theta]
        r, theta, p_r, p_theta = state
        r_dot = p_r / mass #dH/dp_r
        theta_dot = p_theta / (mass * r**2) #dH/dp_theta
        p_r_dot = p_theta**2/(mass * r**3) - (const.G * star.mass * mass)/(r**2) #-dH/dr
        p_theta_dot = 0.0 #-dH/dtheta = 0
        return np.array([r_dot, theta_dot, p_r_dot, p_theta_dot])
    return hamilton_derivatives


def hamiltonian_series(states, star, mass): #H at every step, constant if H has no t, Tong, Classical Dynamics 4.1.4
    r, p_r, p_theta = states[:, 0], states[:, 2], states[:, 3]
    return p_r**2/(2*mass) + p_theta**2/(2*mass*r**2) - (const.G * star.mass * mass)/r



if __name__ == "__main__":
    sun = Star(M_SUN)
    hamilton_derivatives = make_hamilton_derivatives(M_EARTH)

    R0 = 1.0 * AU
    v_circular = np.sqrt(const.G * M_SUN / R0) #Tong, Dynamics & Relativity 4.1
    v0 = 0.8 * v_circular #same ellipse as Stage 2
    T_circular = 2 * np.pi * R0 / v_circular

    dt = T_circular / 1000
    number_of_steps = int(5 * T_circular / dt)

    #Hamilton: start at r = R0, theta = 0, p_r = 0, p_theta = m R0 v0
    hamilton_state0 = [R0, 0.0, 0.0, M_EARTH * R0 * v0]
    time, hamilton_states = run_polar(hamilton_state0, sun, dt, number_of_steps, hamilton_derivatives)
    x_hamilton, y_hamilton = polar_to_xy(hamilton_states[:, 0], hamilton_states[:, 1])

    #Lagrange (Stage 2) with same start
    lagrange_state0 = [R0, 0.0, 0.0, v0 / R0]
    time, lagrange_states = run_polar(lagrange_state0, sun, dt, number_of_steps, lagrange_derivatives)
    x_lagrange, y_lagrange = polar_to_xy(lagrange_states[:, 0], lagrange_states[:, 1])

    difference = np.sqrt((x_hamilton - x_lagrange)**2 + (y_hamilton - y_lagrange)**2)
    H_values = hamiltonian_series(hamilton_states, sun, M_EARTH)
    p_theta_values = hamilton_states[:, 3]

    print("max distance between Hamilton and Lagrange orbits:", difference.max()/AU, "AU")
    print("Hamiltonian relative error:", abs(H_values[-1] - H_values[0])/abs(H_values[0]))
    print("p_theta relative change:", abs(p_theta_values[-1] - p_theta_values[0])/abs(p_theta_values[0]))

    #phase space: several orbits, different starting speeds, Tong, Classical Dynamics 4.1 (phase space = (q, p))
    speed_fractions = [0.7, 0.8, 0.9, 1.0, 1.1, 1.2]
    phase_results = []
    for fraction in speed_fractions:
        state0 = [R0, 0.0, 0.0, M_EARTH * R0 * fraction * v_circular]
        energy0 = hamiltonian(state0, sun, M_EARTH)
        steps_phase = int(4 * T_circular / dt) #long enough to close slowest loop
        time_phase, states_phase = run_polar(state0, sun, dt, steps_phase, hamilton_derivatives)
        phase_results.append((fraction, energy0, states_phase))

    figure = plt.figure(figsize=(14, 4.5))

    orbit_axis = figure.add_subplot(1, 3, 1)
    orbit_axis.plot(x_lagrange/AU, y_lagrange/AU, lw=4, alpha=0.4, label="Lagrange")
    orbit_axis.plot(x_hamilton/AU, y_hamilton/AU, "--", lw=1, color="black", label="Hamilton")
    orbit_axis.plot(0, 0, "o", color="orange", label="Star")
    orbit_axis.set_aspect("equal")
    orbit_axis.set_xlabel("x (AU)")
    orbit_axis.set_ylabel("y (AU)")
    orbit_axis.set_title("Same orbit, two methods")
    orbit_axis.legend(loc="upper right")

    conserved_axis = figure.add_subplot(1, 3, 2)
    conserved_axis.plot(time/YEAR, (H_values - H_values[0])/abs(H_values[0]), label="H")
    conserved_axis.plot(time/YEAR, (p_theta_values - p_theta_values[0])/p_theta_values[0], "--", label="p_theta")
    conserved_axis.set_xlabel("t (years)")
    conserved_axis.set_ylabel("relative change")
    conserved_axis.set_title("Conserved quantities")
    conserved_axis.legend()

    phase_axis = figure.add_subplot(1, 3, 3)
    for fraction, energy0, states_phase in phase_results:
        if fraction == 1.0: #circle: r and p_r never change, a single point in phase space
            phase_axis.plot(states_phase[0, 0]/AU, states_phase[0, 2]/(M_EARTH * 1000), "o", label="1.0 v_circ (circle = point)")
        else:
            phase_axis.plot(states_phase[:, 0]/AU, states_phase[:, 2]/(M_EARTH * 1000), label=str(fraction) + " v_circ") #p_r per kg in km/s
    phase_axis.set_xlabel("r (AU)")
    phase_axis.set_ylabel("p_r / m (km/s)")
    phase_axis.set_title("Phase space (r, p_r)")
    phase_axis.legend(fontsize=8)

    figure.tight_layout()
    plt.show()
