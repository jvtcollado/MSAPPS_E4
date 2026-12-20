"""
Simple_Hydraulic_System.py: Simulate the time evolution of the tank level and mass flow rate through a valve of a 
simple hydraulic system.
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import newton

class SimpleHydraulicSystem:
    def __init__(self):
        self.P0 = 1E5  # [Pa]
        self.P3 = 1E5  # [Pa]
        self.A = 10E-2  # [m^2]
        self.rho = 998  # [kg/s]
        self.Av = 1E-3  # [-]
        self.Ao = 3.10E-4  # [-]
        self.g = 9.81  # [m/s^2]


    def comp_lT(self, MT):
        return MT/(self.rho * self.A)

    def comp_P1(self, lT):
        return self.rho * self.g * lT + self.P0

    def comp_fEo(self, P2):
        return self.Ao * np.sqrt(self.rho * (P2 - self.P3))

    def comp_fEv(self, fEo):
        return fEo

    def residual_Function(self, P2, P1):
        fEo = self.comp_fEo(P2)
        fEv = self.comp_fEv(fEo)
        return fEv - self.Av * np.sqrt(self.rho * (P1 - P2))

    def residual_Derivative(self, P2, P1):
        return (np.sqrt(self.rho) / 2) * ((self.Ao / np.sqrt(P2 - self.P3)) + (self.Av / np.sqrt(P1 - P2)))

    def comp_dMTdt(self, fEv):
        return -fEv

    def forward_Euler(self, MT, dMTdt, delta_t):
        return MT + delta_t * dMTdt

    def Simulate(self, P2_initial, lT0, delta_t):  # Solve the ODE using the explicit Euler method
        # Initial conditions
        print(f"Running a simulation for a simple hydraulic system at delta_t={delta_t}.")
        P2 = P2_initial
        lT = lT0
        MT = self.rho * self.A * lT
        
        # Define vectors
        MT_vector = [MT]  # Tank mass [kg]
        lT_vector = [lT]  # Tank level [m]
        fEv_vector = []  # Mass flow rate through valve [kg/s]
        t_vector = [0]  # Time [s] 
        t = 0
        
        while lT_vector[-1] >= 0.1:
            if t !=0:
                lT = self.comp_lT(MT)
                lT_vector.append(lT)
                MT_vector.append(MT)
                t_vector.append(t)

            # Compute the P1 (pressure between the tank and the valve)
            P1 = self.comp_P1(lT)
            
            # Compute the flow values for the residual function
            fEo = self.comp_fEo(P2)
            fEv = self.comp_fEv(fEo)

            # Compute the correct value of residual function using Newton-Raphson and update values
            P2 = newton(self.residual_Function, P2, fprime=self.residual_Derivative, args=(P1,))
            fEo = self.comp_fEo(P2)
            fEv = self.comp_fEv(fEo)
            fEv_vector.append(fEv)

            # Compute the state derivative and integrating using the forward Euler method
            dMTdt = self.comp_dMTdt(fEv)
            MT = self.forward_Euler(MT, dMTdt, delta_t)
            t = t_vector[-1] + delta_t

        MT_vector = np.array(MT_vector)
        lT_vector = np.array(lT_vector)
        fEv_vector = np.array(fEv_vector)
        t_vector = np.array(t_vector)

        print('Simulation finished.')
    
        return MT_vector, lT_vector, fEv_vector, t_vector
    

    def plot(self, t, lT, fV):
        fig, ax = plt.subplots(2, 1, figsize=(8, 7))

        ax[0].set_title('Tank Level')
        ax[0].plot(t, lT, color='b', label='Tank Level ($l_T$)')
        ax[0].set_xlabel(f'Time [s]')
        ax[0].hlines(0.1, min(t), max(t), color='r', linestyle='--', label='$l_T=0.1$m')
        ax[0].set_xlim(min(t), max(t))
        ax[0].set_ylabel(f'Tank Level $y_T$ [m]')
        ax[0].legend()
        ax[0].grid(True)

        ax[1].set_title('Flow Rate Through the Valve')
        ax[1].plot(t, fV, color='g', label='Flow Rate Through the Valve ($f_V$)')
        ax[1].set_xlabel(f'Time [s]')
        ax[1].set_xlim(min(t), max(t))
        ax[1].set_ylabel(f'Flow Rate $f_V$ [kg/s]')
        ax[1].legend()
        ax[1].grid(True)

        fig.tight_layout()
        fig.savefig(f'Exercise_4_Plots')
        print('Plots saved.')
    
if __name__ == '__main__':
    SHS = SimpleHydraulicSystem()
    MT, lT, fEv, t = SHS.Simulate(P2_initial=1.08e5, lT0=1.0, delta_t=0.001)
    SHS.plot(t=t, lT=lT, fV=fEv)