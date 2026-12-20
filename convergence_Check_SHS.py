"""
convergence_Check_SHS.py: Check that the solution changes by less than 1% when the time step is halved.
"""

import numpy as np
from Simple_Hydraulic_System import SimpleHydraulicSystem 

def convergence_check(sol2, sol1):
    n = min(len(sol1), len(sol2[::2]))
    fine_sol, coarse_sol = sol2[::2][:n], sol1[:n]
    diff = np.abs(fine_sol - coarse_sol) / np.abs(coarse_sol)  
    ind = np.argmax(diff)
    return diff, ind

SHS = SimpleHydraulicSystem()
test_dt = 0.001
MT1, lT1, fEv1, t = SHS.Simulate(P2_initial=1.08e5, lT0=1.0, delta_t=test_dt)
MT2, lT2, fEv2, _ = SHS.Simulate(P2_initial=1.08e5, lT0=1.0, delta_t=test_dt/2)

MTdiff, indMTdiff = convergence_check(MT2, MT1)
lTdiff, indlTdiff = convergence_check(lT2, lT1)
fEvdiff, indfEvdiff = convergence_check(fEv2, fEv1)

print(f'MT maximum percentage difference: {MTdiff[indMTdiff] * 100}% at t = {t[indMTdiff]:.3f} s', 
      'PASS' if MTdiff[indMTdiff] < 0.01 else 'FAIL')
print(f'lT maximum percentage difference: {lTdiff[indlTdiff] * 100}% at t = {t[indlTdiff]:.3f} s', 
      'PASS' if lTdiff[indlTdiff] < 0.01 else 'FAIL')
print(f'fEv maximum percentage difference: {fEvdiff[indfEvdiff] * 100}% at t = {t[indfEvdiff]:.3f} s', 
      'PASS' if fEvdiff[indfEvdiff] < 0.01 else 'FAIL')