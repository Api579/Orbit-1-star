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
