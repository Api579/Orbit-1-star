import matplotlib.pyplot as plt
import numpy as np
import scipy.constants as const

class Star:
    def __init__(self, mass, coordinates=(0.0,0.0,0.0)):
        self.mass = float(mass) # in kg
        self.coordinates = np.array(coordinates) #x,y,z
    def field(self, position): #position (or coordinates) of test point, diff naming, prevent confusion
        distance_vector = np.asarray(position, dtype=float) - self.coordinates
        distance_length = np.linalg.norm(distance_vector)
        direction = distance_vector/distance_length
        magnitude = -(const.G * self.mass)/(distance_length**2) # Tong, Dynamics & Relativity 2.3.1
        field_value = magnitude * direction 
        return field_value

    def potential(self, position):
        distance_vector = np.asarray(position, dtype=float) - self.coordinates
        distance_length = np.linalg.norm(distance_vector)
        magnitude = -(const.G * self.mass)/(distance_length) # Tong, Dynamics & Relativity 2.3.2
        potential_value = magnitude
        return potential_value



class planet:
    def __init__(self, mass, position, velocity):
        self.mass = float(mass) # in kg
        self.position = np.array(position, dtype=float) #x,y,z in m
        self.velocity = np.array(velocity, dtype=float) #vx,vy,vz in m/s

    def get_state(self): #6 numbers, 2nd order ODE -> 1st order system, MIT OCW 18.03 Spring 2010
        state = np.concatenate((self.position, self.velocity)) #[x,y,z,vx,vy,vz]
        return state

    def set_state(self, state):
        self.position = state[0:3].copy() #first 3 = position
        self.velocity = state[3:6].copy() #last 3 = velocity

    def kinetic_energy(self):
        speed_squared = np.dot(self.velocity, self.velocity) #v.v
        kinetic_value = 0.5 * self.mass * speed_squared # Tong, Classical Dynamics 1.2.3 eq (1.5)
        return kinetic_value

    def potential_energy(self, star):
        potential_value = self.mass * star.potential(self.position) #star.potential is per kg, x mass -> J
        return potential_value

    def total_energy(self, star):
        energy_value = self.kinetic_energy() + self.potential_energy(star) # Tong, Classical Dynamics 1.2.3 eq (1.10), should stay constant
        return energy_value



def derivatives(state, star): #d(state)/dt
    position = state[0:3]
    velocity = state[3:6]
    d_position = velocity #dr/dt = v
    d_velocity = star.field(position) #dv/dt = F/m = field, m cancels, Tong, Classical Dynamics 1.2 eq (1.1)
    return np.concatenate((d_position, d_velocity))


def euler_step(state, dt, star):
    slope = derivatives(state, star) #slope at start, m_k = F(x_k, y_k)
    new_state = state + slope * dt #y_k+1 = y_k + m_k h, MIT OCW 18.03 Spring 2010 Class 2 [2], error at most ~ h
    return new_state


def rk2_step(state, dt, star): #improved Euler / RK2 / Heun
    slope_start = derivatives(state, star) #slope at start of Euler strut
    strut_end = state + slope_start * dt #end of Euler strut
    slope_end = derivatives(strut_end, star) #poll slope at end of strut
    average_slope = (slope_start + slope_end)/2 #use the average, MIT OCW 18.03 Spring 2010 Class 2 [4], error at most ~ h^2
    new_state = state + average_slope * dt
    return new_state



def run(step_function, body, star, dt, number_of_steps):
    time = np.zeros(number_of_steps + 1) #s
    states = np.zeros((number_of_steps + 1, 6)) #one row per step
    energy = np.zeros(number_of_steps + 1) #J

    state = body.get_state()
    states[0] = state
    energy[0] = body.total_energy(star)

    for i in range(1, number_of_steps + 1):
        state = step_function(state, dt, star) #integrator only touches state, not body
        body.set_state(state)
        time[i] = time[i-1] + dt
        states[i] = state
        energy[i] = body.total_energy(star)

    return time, states, energy


def plot_results(results):
    figure = plt.figure(figsize=(14, 4.5))

    orbit_axis = figure.add_subplot(1, 3, 1) #orbit, x-y plane
    for label, (time, states, energy) in results.items():
        orbit_axis.plot(states[:, 0]/AU, states[:, 1]/AU, label=label, lw=1)
    orbit_axis.plot(0, 0, "o", color="orange", label="Star")
    orbit_axis.set_aspect("equal") #circle must look like a circle
    orbit_axis.set_xlabel("x (AU)")
    orbit_axis.set_ylabel("y (AU)")
    orbit_axis.set_title("Orbit (x-y plane)")
    orbit_axis.legend(loc="upper right")

    z_axis = figure.add_subplot(1, 3, 2) #out of plane motion
    for label, (time, states, energy) in results.items():
        z_axis.plot(time/YEAR, states[:, 2]/AU, label=label)
    z_axis.set_xlabel("t (years)")
    z_axis.set_ylabel("z (AU)")
    z_axis.set_title("z vs t")
    z_axis.legend()

    energy_axis = figure.add_subplot(1, 3, 3) #relative energy error, raw J too big to see drift
    for label, (time, states, energy) in results.items():
        energy_axis.plot(time/YEAR, (energy - energy[0])/abs(energy[0]), label=label)
    energy_axis.set_xlabel("t (years)")
    energy_axis.set_ylabel("(E - E0)/|E0|")
    energy_axis.set_title("Relative energy error")
    energy_axis.legend()

    figure.tight_layout()
    plt.show()


def animate_orbit(states, step_skip=5): #Jake VanderPlas, Matplotlib Animation Tutorial (FuncAnimation)
    from matplotlib import animation
    figure, axis = plt.subplots(figsize=(5, 5))
    axis.set_xlim(-1.5, 1.5)
    axis.set_ylim(-1.5, 1.5)
    axis.set_aspect("equal")
    axis.plot(0, 0, "o", color="orange") #star
    planet_dot, = axis.plot([], [], "o", color="blue")
    trail, = axis.plot([], [], "-", lw=1, color="blue")

    def init():
        planet_dot.set_data([], [])
        trail.set_data([], [])
        return planet_dot, trail

    def animate(frame):
        i = frame * step_skip
        planet_dot.set_data([states[i, 0]/AU], [states[i, 1]/AU])
        trail.set_data(states[:i+1, 0]/AU, states[:i+1, 1]/AU)
        return planet_dot, trail

    number_of_frames = len(states) // step_skip
    orbit_animation = animation.FuncAnimation(figure, animate, init_func=init, frames=number_of_frames, interval=20, blit=True)
    plt.show()
    return orbit_animation



# ---------- constants, SI ----------
M_SUN = 1.9884e30 # kg, NASA NSSDC Sun Fact Sheet
M_EARTH = 5.9722e24 # kg, NASA NSSDC Sun Fact Sheet (Earth column)
AU = const.astronomical_unit # m
YEAR = const.year # s, 365 days



if __name__ == "__main__":
    sun = Star(M_SUN)

    R0 = 1.0 * AU #starting radius
    v_circular = np.sqrt(const.G * M_SUN / R0) #|field| = v^2/R for circle, centripetal accel, Tong, Dynamics & Relativity 4.1
    T_orbit = 2 * np.pi * R0 / v_circular #s, one orbit = circumference/speed

    dt = T_orbit / 1000 #s
    number_of_steps = int(10 * T_orbit / dt) #10 orbits

    #task 1.7: write down what you expect each plot to show BEFORE running

    results = {}
    for label, step_function in [("Euler", euler_step), ("RK2", rk2_step)]:
        earth = planet(M_EARTH, (R0, 0, 0), (0, v_circular, 0)) #fresh planet each run
        results[label] = run(step_function, earth, sun, dt, number_of_steps)

    plot_results(results)

    #task 1.9: halve dt twice, how does final energy error change? Euler at most ~ h, RK2 at most ~ h^2 (MIT OCW 18.03 Spring 2010 Class 2)
    for label, step_function in [("Euler", euler_step), ("RK2", rk2_step)]:
        for divisor in [1000, 2000, 4000]:
            dt_test = T_orbit / divisor
            earth = planet(M_EARTH, (R0, 0, 0), (0, v_circular, 0))
            time, states, energy = run(step_function, earth, sun, dt_test, int(10 * T_orbit / dt_test))
            final_error = abs(energy[-1] - energy[0])/abs(energy[0])
            print(label, "dt = T/" + str(divisor), "final energy error =", final_error)

    #task 1.12: animate RK2 orbit
    animate_orbit(results["RK2"][1])
