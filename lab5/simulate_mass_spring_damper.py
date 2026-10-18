"""
Mass Spring Damper Verification & Reachability Analysis (Lab 5)
Equivalent Python implementation matching CORA results and figures.
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Polygon
from scipy.integrate import solve_ivp
import scipy.linalg

# ---------------------------------------------------------
# 1. System Parameters
# ---------------------------------------------------------
m = 1.0  # mass
b = 2.0  # damping constant
k = 4.0  # spring constant

# Linear system: y_dot = A * y
# y1 = position, y2 = velocity
A = np.array([
    [0.0, 1.0],
    [-k / m, -b / m]
])

# ---------------------------------------------------------
# 2. Figure 1: Single point simulation with ODE45 (RK45)
# ---------------------------------------------------------
t_span = (0.0, 10.0)
t_eval = np.linspace(0.0, 10.0, 500)
y0 = [-10.0, 0.0]

sol = solve_ivp(lambda t, y: A @ y, t_span, y0, t_eval=t_eval, method='RK45')

fig1, axes1 = plt.subplots(1, 3, figsize=(12, 3.5))

# Subplot 1: y1 vs t
axes1[0].plot(sol.t, sol.y[0], 'b-', linewidth=1.5)
axes1[0].set_xlabel('t')
axes1[0].set_ylabel(r'$y_1$')
axes1[0].set_title(r'$y_1\ \mathrm{(position)\ vs\ time}$')
axes1[0].grid(True, linestyle='--', alpha=0.6)

# Subplot 2: y2 vs t
axes1[1].plot(sol.t, sol.y[1], 'b-', linewidth=1.5)
axes1[1].set_xlabel('t')
axes1[1].set_ylabel(r'$y_2$')
axes1[1].set_title(r'$y_2\ \mathrm{(velocity)\ vs\ time}$')
axes1[1].grid(True, linestyle='--', alpha=0.6)

# Subplot 3: y1 vs y2
axes1[2].plot(sol.y[0], sol.y[1], 'b-', linewidth=1.5)
axes1[2].set_xlabel(r'$y_1$')
axes1[2].set_ylabel(r'$y_2$')
axes1[2].set_title(r'$y_1\ \mathrm{vs}\ y_2$')
axes1[2].grid(True, linestyle='--', alpha=0.6)

plt.tight_layout()
from pathlib import Path
OUTPUT_DIR = Path(__file__).resolve().parent
fig1_path = str(OUTPUT_DIR / 'figure_1_simulation.png')
plt.savefig(fig1_path, dpi=200)
plt.close(fig1)
print(f"Saved Figure 1 to {fig1_path}")

# ---------------------------------------------------------
# 3. Figure 2: Reachability Analysis (t = 0 to 4)
# ---------------------------------------------------------
# Initial box: y1 in [-12.5, -7.5], y2 in [0, 5]
y1_min, y1_max = -12.5, -7.5
y2_min, y2_max = 0.0, 5.0
init_vertices = np.array([
    [y1_min, y2_min],
    [y1_max, y2_min],
    [y1_max, y2_max],
    [y1_min, y2_max]
])

dt = 0.02
time_steps = np.arange(0.0, 4.0 + dt, dt)

# Propagate reachable sets
reach_tubes_y1 = []
reach_tubes_y2 = []
reach_polygons = []

for t in time_steps:
    expAt = scipy.linalg.expm(A * t)
    v_t = (expAt @ init_vertices.T).T
    reach_polygons.append(v_t)
    reach_tubes_y1.append([v_t[:, 0].min(), v_t[:, 0].max()])
    reach_tubes_y2.append([v_t[:, 1].min(), v_t[:, 1].max()])

reach_tubes_y1 = np.array(reach_tubes_y1)
reach_tubes_y2 = np.array(reach_tubes_y2)

# Random simulations from initial set
np.random.seed(42)
sim_trajectories = []
for _ in range(25):
    p0 = [np.random.uniform(y1_min, y1_max), np.random.uniform(y2_min, y2_max)]
    sim_res = solve_ivp(lambda t, y: A @ y, (0.0, 4.0), p0, t_eval=time_steps, method='RK45')
    sim_trajectories.append(sim_res)

# Verification regions
unsafe_box = [0.0, 5.0, 10.0, 15.0]  # [y1_min, y1_max, y2_min, y2_max]
unsafe_vertices = np.array([
    [0.0, 10.0],
    [5.0, 10.0],
    [5.0, 15.0],
    [0.0, 15.0]
])
goal_box = [-0.1, 0.1, -0.1, 0.1]

fig2 = plt.figure(figsize=(10, 8))

# Subplot 1: y1 vs time
ax1 = plt.subplot(2, 2, 1)
ax1.fill_between(time_steps, reach_tubes_y1[:, 0], reach_tubes_y1[:, 1], color='#3399ff', alpha=0.7, label='Reachable set')
for sim in sim_trajectories:
    ax1.plot(sim.t, sim.y[0], 'k-', linewidth=0.5, alpha=0.7)
ax1.set_xlabel('t')
ax1.set_ylabel(r'$y_1$')
ax1.set_title(r'$y_1\ \mathrm{(position)\ vs\ time}$')
ax1.set_xlim(0, 4)
ax1.grid(True, linestyle='--', alpha=0.5)

# Subplot 2: y2 vs time
ax2 = plt.subplot(2, 2, 2)
ax2.fill_between(time_steps, reach_tubes_y2[:, 0], reach_tubes_y2[:, 1], color='#3399ff', alpha=0.7)
for sim in sim_trajectories:
    ax2.plot(sim.t, sim.y[1], 'k-', linewidth=0.5, alpha=0.7)
ax2.set_xlabel('t')
ax2.set_ylabel(r'$y_2$')
ax2.set_title(r'$y_2\ \mathrm{(velocity)\ vs\ time}$')
ax2.set_xlim(0, 4)
ax2.grid(True, linestyle='--', alpha=0.5)

# Subplot 3: Phase portrait (y2 vs y1)
ax3 = plt.subplot(2, 2, 3)
for poly in reach_polygons[::2]:
    ax3.add_patch(Polygon(poly, closed=True, facecolor='#3399ff', edgecolor='#1a75ff', alpha=0.4))

init_patch = Polygon(init_vertices, closed=True, facecolor='none', edgecolor='#00cccc', linewidth=1.5, label='Initial set')
ax3.add_patch(init_patch)

unsafe_patch = Rectangle((unsafe_box[0], unsafe_box[2]), unsafe_box[1] - unsafe_box[0], unsafe_box[3] - unsafe_box[2],
                         facecolor='#ff6666', edgecolor='red', alpha=0.6, label='Unsafe set')
ax3.add_patch(unsafe_patch)

goal_patch = Rectangle((goal_box[0], goal_box[2]), goal_box[1] - goal_box[0], goal_box[3] - goal_box[2],
                       facecolor='#33cc33', edgecolor='green', alpha=0.7, label='Goal set')
ax3.add_patch(goal_patch)

for sim in sim_trajectories:
    ax3.plot(sim.y[0], sim.y[1], 'k-', linewidth=0.5, alpha=0.8)

ax3.set_xlabel(r'$y_1$')
ax3.set_ylabel(r'$y_2$')
ax3.set_title(r'$y_2\ \mathrm{vs}\ y_1$')
ax3.set_xlim(-15, 5)
ax3.set_ylim(-5, 15)
ax3.grid(True, linestyle='--', alpha=0.5)

# Subplot 4: Zoom at t = 4
ax4 = plt.subplot(2, 2, 4)
v_final = reach_polygons[-1]
final_poly = Polygon(v_final, closed=True, facecolor='#3399ff', edgecolor='#0055ff', alpha=0.7, label='Reachable set at t=4')
ax4.add_patch(final_poly)

goal_patch_zoom = Rectangle((goal_box[0], goal_box[2]), goal_box[1] - goal_box[0], goal_box[3] - goal_box[2],
                            facecolor='#33cc33', edgecolor='green', alpha=0.7, label='Goal set')
ax4.add_patch(goal_patch_zoom)

ax4.set_xlabel(r'$y_1$')
ax4.set_ylabel(r'$y_2$')
ax4.set_title(r'$y_2\ \mathrm{vs}\ y_1\ \mathrm{at}\ t=4$')
ax4.set_xlim(-0.25, 0.1)
ax4.set_ylim(-0.1, 0.4)
ax4.grid(True, linestyle='--', alpha=0.5)

handles = [goal_patch, unsafe_patch, Polygon([[0,0]], facecolor='#3399ff', edgecolor='#1a75ff', alpha=0.6, label='Reachable set'),
           init_patch, plt.Line2D([0], [0], color='k', lw=1, label='Simulations')]
fig2.legend(handles=handles, labels=['Goal set', 'Unsafe set', 'Reachable set', 'Initial set', 'Simulations'],
            loc='center right', bbox_to_anchor=(0.98, 0.5))

plt.tight_layout(rect=[0, 0, 0.85, 1])
fig2_path = str(OUTPUT_DIR / 'figure_2_reachability.png')
plt.savefig(fig2_path, dpi=200)
plt.close(fig2)
print(f"Saved Figure 2 to {fig2_path}")

# Convex polygon intersection using Separating Axis Theorem (SAT)
def sat_intersects(poly1, poly2):
    for poly in [poly1, poly2]:
        for i in range(len(poly)):
            p1 = poly[i]
            p2 = poly[(i+1)%len(poly)]
            edge = p2 - p1
            normal = np.array([-edge[1], edge[0]])
            proj1 = poly1 @ normal
            proj2 = poly2 @ normal
            if proj1.max() < proj2.min() or proj2.max() < proj1.min():
                return False
    return True

unsafe_hit = any(sat_intersects(poly, unsafe_vertices) for poly in reach_polygons)
print("\nVerification Checks:")
print(f"- Safety check (Unsafe set avoided?): {'PASSED (Safe - region not entered)' if not unsafe_hit else 'FAILED (Hit unsafe set)'}")

# Check goal containment at t=4
f_y1_min, f_y1_max = v_final[:, 0].min(), v_final[:, 0].max()
f_y2_min, f_y2_max = v_final[:, 1].min(), v_final[:, 1].max()
goal_reached = (f_y1_min >= goal_box[0] and f_y1_max <= goal_box[1] and
                f_y2_min >= goal_box[2] and f_y2_max <= goal_box[3])
print(f"- Goal check (Contained in goal at t=4?): {'PASSED' if goal_reached else 'FAILED (Violated, reachable set outside goal)'}")
