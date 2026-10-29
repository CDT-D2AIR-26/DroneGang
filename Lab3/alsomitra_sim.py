"""Closed-loop flights of the Alsomitra drone in Python, with Colin's PID or a Lab 3 network.

The dynamics are lab5/alsomitra_glider_dynamics.m, which for these flights (angle of attack
between -90 and 0 degrees) is Colin's nondimfreelyfallingplate3.m, the model behind his PID
flights in Training_Data_680.csv: it reproduces them to within 0.1 mm (check_sim_vs_colin.py).
Plus his error state: a look-ahead distance from the line y = -x, in metres. The PID and
the flight loop follow his Alsomitra_Control_Simulation.m (phd repo, Alsomitra_NNCS):
40 control steps of 0.5 s (20 s), e_x = 0.19 + 0.05 error - 0.5 (change in error),
clipped to the actuator limits [0.181, 0.193].

Used by dagger.py to label the states a network visits with the command Colin's PID would
give there, and to score how close each network's flights stay to the line.
"""
import numpy as np
from scipy.integrate import solve_ivp

from drone_data import NORMALISATION_CSV

CHORD = 0.07                     # m; positions in the state are in chord lengths
EX_MIN, EX_MAX = 0.181, 0.193    # actuator limits on e_x
STEPS, DT = 40, 0.5              # Colin's data: 40 control steps of 0.5 s

_c = np.loadtxt(NORMALISATION_CSV, delimiter=",")
CENTRE, SCALE = _c[0], _c[1]     # 6 inputs then e_x

# Aerodynamic and physical parameters (lab5/alsomitra_glider_dynamics.m)
C_L1, C_L2, C_D0, C_D1, C_D_pi_2, C_0_CP, C_1_CP, C_2_CP, C_R = [
    5.18218452125279, 0.807506506794260, 0.105977518471870, 4.93681162104530, 1.49958010664229,
    0.238565281050545, 2.85289007725274, 0.368933365279324, 1.73001889433847]
l_chord, mass, rho_f, a_semi, b_semi, span = 0.07, 3.175e-4, 1.225, 0.03375, 5.0e-4, 0.1745
rho_s = mass / (np.pi * a_semi * b_semi)
m_prime = 4.0 * mass / (np.pi * rho_f * l_chord ** 2 * span)
gamma = rho_f / (rho_s - rho_f)
alpha0, delta = np.deg2rad(14.0), np.deg2rad(6.0)


def dynamics(state, e_x):
    """d/dt of (vx, vy, omega, theta, x, y, error) for actuator position e_x."""
    v_xp, v_yp, omega, theta, x_pos, y_pos, err = state
    alpha = np.arctan(v_yp / v_xp) if abs(v_xp) > 1e-6 else 0.0
    F = (1.0 - np.tanh((-alpha - alpha0) / delta)) / 2.0
    C_L = -(F * C_L1 * np.sin(-alpha) + (1.0 - F) * C_L2 * np.sin(2.0 * (-alpha)))
    C_D = F * (C_D0 + C_D1 * np.sin(alpha ** 2)) + (1.0 - F) * C_D_pi_2 * np.sin(alpha) ** 2
    eps = F * (C_0_CP - C_1_CP * alpha ** 2) + (1.0 - F) * C_2_CP * (1.0 + alpha / (np.pi / 2.0))
    v_rel = np.sqrt(v_xp ** 2 + (v_yp - omega * e_x) ** 2)
    L_Tx = (2.0 / np.pi) * C_L * v_rel * (v_yp - omega * e_x)
    L_Ty = (2.0 / np.pi) * C_L * v_rel * (-v_xp)
    L_Rx = (-2.0 / np.pi) * C_R * omega * (v_yp - omega * e_x)
    L_Ry = (-2.0 / np.pi) * C_R * omega * (-v_xp)
    D_x = (-2.0 / np.pi) * C_D * v_rel * v_xp
    D_y = (-2.0 / np.pi) * C_D * v_rel * (v_yp - omega * e_x)
    plus_minus = 2 * (2.0 * e_x + 1.0) ** 4
    inertia = (mass * (a_semi ** 2 + b_semi ** 2) / (rho_f * l_chord ** 4)) + 1.0 / 32.0 + e_x ** 2
    domega = ((-C_D_pi_2 / (32.0 * np.pi)) * omega * np.sqrt(omega ** 2 + 1e-5) * plus_minus
              + (L_Ty + D_y) * (eps - e_x) - gamma * e_x * np.cos(theta)) / inertia
    dv_x = (1.0 / m_prime) * ((m_prime + 1.0) * omega * v_yp - e_x * omega ** 2 + (L_Tx + L_Rx) + D_x - np.sin(theta))
    dv_y = (1.0 / (m_prime + 1.0)) * (-m_prime * omega * v_xp + domega * e_x + (L_Ty + L_Ry) + D_y - np.cos(theta))
    dx = v_xp * np.cos(theta) - v_yp * np.sin(theta)
    dy = v_xp * np.sin(theta) + v_yp * np.cos(theta)
    # Colin's error state: filtered look-ahead distance from the line y = -x, in metres
    derr = (y_pos + dy) * CHORD + CHORD * (x_pos + dx) - err
    return [dv_x, dv_y, domega, omega, dx, dy, derr]


def step(state, e_x):
    sol = solve_ivp(lambda t, s: dynamics(s, e_x), (0.0, DT), state, rtol=1e-6, atol=1e-8)
    return sol.y[:, -1]


class PID:
    """Colin's PID; call it once per step, with the error state at the start of the step."""

    def __init__(self):
        self.previous = 0.0

    def __call__(self, error):
        derivative = self.previous - error
        self.previous = error
        return float(np.clip(0.19 + 0.05 * error - 0.5 * derivative, EX_MIN, EX_MAX))


def normalise_inputs(states6):
    return ((np.atleast_2d(states6) - CENTRE[:6]) / SCALE[:6]).astype(np.float32)


def normalise_ex(e_x):
    return (np.asarray(e_x) - CENTRE[6]) / SCALE[6]


def initial_state(h0, theta0=0.0):
    return np.array([1.0, 0.0, 0.0, theta0, 0.0, h0 / CHORD, 0.0])


def fly(controller, h0, theta0=0.0, steps=STEPS):
    """Fly one flight. controller: "pid", or a function from normalised inputs (n, 6) to
    normalised e_x (n,). Returns states at each decision (steps, 7), the command applied,
    and the command Colin's PID would have given at that state (its error history follows
    the flight actually flown)."""
    state, pid = initial_state(h0, theta0), PID()
    states, applied, pid_cmd = [], [], []
    for _ in range(steps):
        label = pid(state[6])
        if controller == "pid":
            e_x = label
        else:
            raw = float(controller(normalise_inputs(state[:6]))[0])
            e_x = float(np.clip(raw * SCALE[6] + CENTRE[6], EX_MIN, EX_MAX))
        states.append(state.copy()); applied.append(e_x); pid_cmd.append(label)
        state = step(state, e_x)
    return np.array(states), np.array(applied), np.array(pid_cmd), state


def line_distance(state):
    """Signed distance from the target line y = -x in metres (+ above it)."""
    return (state[4] + state[5]) * CHORD
