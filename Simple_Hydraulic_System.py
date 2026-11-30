import numpy as np
import matplotlib.pyplot as plt

class SimpleHydraulicSystem:
    def __init__(self, P3, P0, rho, Av, Ao, g):
        self.P0 = 101325  # [Pa]
        self.P3 = 10E5  # [Pa]
        self.A = 10E-2  # [m^2]
        self.rho = 998  # [kg/s]
        self.Av = 10E-3  # [-]
        self.Ao = 3.10E-4  # [-]
        self.g = 9.81  # [m/s^2]


    def dldt(self, fEv):
        return fEv / (self.rho * self.A)

    def MT(self, lT):
        return self.rho * self.A * lT