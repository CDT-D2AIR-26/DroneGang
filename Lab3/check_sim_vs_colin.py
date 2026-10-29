"""Check alsomitra_sim.py against Colin's own data: fly his PID from the release heights of
his 17 recorded flights (python_training/data/Training_Data_680.csv, made by his MATLAB
Alsomitra_Control_Simulation.m) and compare every recorded row.

Run from Lab3/:  python check_sim_vs_colin.py
"""
import numpy as np

import alsomitra_sim as sim
from drone_data import PID_CSV_PATH, PID_FLIGHTS, PID_STEPS


def main():
    recorded = np.loadtxt(PID_CSV_PATH, delimiter=",").reshape(PID_FLIGHTS, PID_STEPS, 8)
    position, other, command = [], [], []
    for k in range(PID_FLIGHTS):
        states, applied, _, last = sim.fly("pid", 0.10 + 0.0125 * k, 0.0)
        after = np.vstack([states[1:], last])          # his row j is the state after step j
        rec = recorded[k]
        position.append(np.abs(after[:, 4:6] - rec[:, 4:6]).max())
        other.append(np.abs(after[:, [0, 1, 2, 3, 6]] - rec[:, [0, 1, 2, 3, 6]]).max())
        command.append(np.abs(applied - rec[:, 7]).max())
    print(f"{PID_FLIGHTS} flights x {PID_STEPS} steps against Colin's recorded data, largest difference:")
    print(f"  position: {max(position):.2e} chord lengths ({max(position) * sim.CHORD * 1000:.2f} mm)")
    print(f"  velocities, pitch rate, pitch, error state: {max(other):.2e}")
    print(f"  PID command: {max(command):.2e} (actuator range {sim.EX_MAX - sim.EX_MIN:.3f})")


if __name__ == "__main__":
    main()
