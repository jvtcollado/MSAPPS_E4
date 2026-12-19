import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import newton

class SimpleHydraulicSystem:
    def __init__(self):
        self.P0 = 101325  # [Pa]
        self.P3 = 10E5  # [Pa]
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

    def residual_Function(self, fEv, P1, P2):
        return fEv - self.Av * np.sqrt(self.rho * (P1 - P2))

    def comp_dMTdt(self, fEv):
        return -fEv

    def forward_Euler(self, MT, dMTdt, h):
        return MT + h * dMTdt

    def Simulate(self, P2_initial, lT0, h, dt):  # Solve the ODE using the explicit Euler method
        # Initial conditions
        print("Running a simulation for a simple hydraulic system.")
        P2 = P2_initial
        MT = self.rho * self.A * lT
        lT = lT0

        # Define vectors
        MT_vector = [MT]  # Tank mass [kg]
        lT_vector = [lT]  # Tank level [m]
        fEv_vector = []  # Mass flow rate through valve [kg/s]
        t_vector = np.arange(0, 10, dt)  # Time [s] 

        for t in t_vector:
            print(t)
            if t !=0:
                lT = self.comp_lT(MT)
                lT_vector.append(lT)
                MT_vector.append(MT)

            # Compute the P1 (pressure between the tank and the valve)
            P1 = self.comp_P1(lT)

            # Compute the residual function
            fEo = self.comp_fEo(P2)
            fEv = self.comp_fEv(fEo)
            P2res = self.residual_Function(fEv, P1, P2)

            # Compute the correct value of residual function using Newton-Raphson and update values
            P2 = newton(P2res, P2)
            fEo = self.comp_fEo(P2)
            fEv = self.comp_fEv(fEo)
            fEv_vector.append(fEv)

            # Compute the state derivative and integrating using the forward Euler method
            dMTdt = self.comp_dMTdt(fEv)
            MT = self.forward_Euler(MT, dMTdt, h)

        MT_vector = np.array(MT_vector)
        lT_vector = np.array(lT_vector)
        fEv_vector = np.array(fEv_vector)

        return MT_vector, lT_vector, fEv_vector, t_vector
    

    def plot(self, t, lT, fV):
        fig, ax = plt.subplots(1, 2, sharex=True)

        ax[0].set_title('Tank Level')
        ax[0].plot(t, lT, color='b', label='Tank Level')
        ax[0].set_xlabel(f'Time [s]')
        ax[0].set_ylabel(f'Tank Level $y_T$ [m]')
        ax[0].grid(True)

        ax[1].set_title('Flow Rate Through the Valve')
        ax[1].plot(t, fV, color='g', label='Flow Rate Through the Valve')
        ax[1].set_xlabel(f'Time [s]')
        ax[1].set_ylabel(f'Flow Rate $f_V$ [kg/s]')
        ax[1].grid(True)

        plt.show()
        fig.savefig(f'Exercise_4_Plots')
    

SHS = SimpleHydraulicSystem()
MT, lT, fEv, t = SHS.Simulate(P2_initial=10e5, lT0=1.0, h=0.01, dt=0.001)
SHS.plot(t=t, lT=lT, fV=fEv)