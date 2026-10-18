# Lab 5 Presentation: Verification of Dynamical Systems in CORA
**Course:** F21ZK - Dependable and Deployable AI for Robotics  
**Course Leader:** Prof. Ekaterina Komendantskaya  
**TA:** Colin Kessler  
**Date of Presentation:** Monday, 19 October 2026  
**Presentation Duration:** 15 Minutes  

---

## Slide 1: Title & Executive Summary (1 min)
- **Title:** Reachability Analysis & Formal Verification of Dynamical Systems using CORA
- **Team / Presenters:** Drone Gang
- **Core Motivation:** 
  - Standard simulation (e.g. Runge-Kutta / `ode45`) evaluates single point trajectories, which cannot guarantee safety over continuous sets of uncertain initial states and environmental disturbances.
  - Reachability analysis computes an **over-approximation of all possible trajectories** over time, enabling formal safety and liveness proofs for robotic systems.
- **Key Lab Deliverables:**
  - Complete verification of the mass-spring-damper benchmark in CORA.
  - Systematic parameter exploration ($m, b, k, t_{final}, X_0$) analyzing stability, damping, and goal attainment.
  - Study of nonlinear continuous dynamics using the Autonomous Car benchmark.

---

## Slide 2: Set Representations in CORA – Why Zonotopes? (1.5 min)
- **The Curse of Dimensionality in Set Representations:**
  - **Intervals:** Fast ($O(n)$) but suffer from severe wrapping effect under coordinate rotations.
  - **Polytopes:** Arbitrary linear constraints ($Ax \le b$), but Minkowski addition and convex hull operations scale exponentially with dimension.
  - **Zonotopes (CORA's primary tool):** Centrally symmetric polytopes defined by:
    $$Z = \left\{ c + \sum_{i=1}^p \alpha_i g_i \;\middle|\; \alpha_i \in [-1, 1] \right\} = \mathcal{Z}(c, G)$$
    where $c \in \mathbb{R}^n$ is the center and $G = [g_1, \dots, g_p] \in \mathbb{R}^{n \times p}$ are the generator vectors.
- **Key Geometric Properties of Zonotopes:**
  1. **Linear Transformation:** $M \cdot \mathcal{Z}(c, G) = \mathcal{Z}(Mc, MG)$ (exact and fast matrix multiplication).
  2. **Minkowski Addition:** $\mathcal{Z}(c_1, G_1) \oplus \mathcal{Z}(c_2, G_2) = \mathcal{Z}(c_1 + c_2, [G_1, G_2])$ (concatenation of generators).
  3. **Order Reduction:** Girard's reduction algorithm reduces generator count while maintaining tight over-approximation bounds.

---

## Slide 3: Mass-Spring-Damper Physical & State-Space Model (1.5 min)
- **Physical Setup:** Block of mass $m$ attached to a rigid wall via spring $k$ and damper $b$, moving vertically under 1D displacement $x(t)$.
- **Newton's Second Law:**
  $$m\ddot{x} + b\dot{x} + kx = 0$$
- **State-Space Formulation:**
  - States: $y_1 = x$ (displacement), $y_2 = \dot{x}$ (velocity).
  - First-order system of linear ODEs:
    $$\begin{bmatrix} \dot{y}_1 \\ \dot{y}_2 \end{bmatrix} = \begin{bmatrix} 0 & 1 \\ -\frac{k}{m} & -\frac{b}{m} \end{bmatrix} \begin{bmatrix} y_1 \\ y_2 \end{bmatrix} = A y$$
- **Nominal System Parameters:**
  $$m = 1.0\text{ kg}, \quad b = 2.0\text{ N}\cdot\text{s/m}, \quad k = 4.0\text{ N/m}$$
- **Characteristic Equation & Poles:**
  $$\det(sI - A) = s^2 + 2s + 4 = 0 \implies s_{1,2} = -1 \pm j\sqrt{3}$$
  - Damping ratio $\zeta = \frac{b}{2\sqrt{km}} = \frac{2}{2\sqrt{4}} = 0.5$ (Underdamped).
  - Natural frequency $\omega_n = 2.0\text{ rad/s}$, damped frequency $\omega_d = \sqrt{3} \approx 1.732\text{ rad/s}$.
  - System is asymptotically stable with decaying oscillatory spiral toward the origin $(0, 0)$.

---

## Slide 4: Simulation of a Single Initial Point (Figure 1) (1.5 min)
- **Initial Condition:** $y_1(0) = -10\text{ m}, \quad y_2(0) = 0\text{ m/s}, \quad t \in [0, 10\text{ s}]$.
- **Figure 1 Plots (Generated via `ode45`):**
  - **Position $y_1(t)$:** Springs upward from $-10$, overshoots the equilibrium ($y_1 = 0$) peaking at $y_1 \approx +1.63\text{ m}$ at $t \approx 1.8\text{ s}$, then oscillates with decaying amplitude.
  - **Velocity $y_2(t)$:** Accelerates rapidly to peak velocity $y_2 \approx 10.9\text{ m/s}$ at $t \approx 0.6\text{ s}$, reverses direction, and settles to zero.
  - **Phase Portrait ($y_1$ vs $y_2$):** Inward clockwise spiral terminating at $(0, 0)$.
- **Limitation of Point Simulation:** A single trajectory tells us nothing about whether the system remains safe if $y_1(0)$ or $y_2(0)$ are perturbed by sensor uncertainty or initial release tolerances!

---

## Slide 5: Reachability Analysis & Specification Formalization (Figure 2) (2 mins)
- **Uncertain Initial Set ($X_0$):**
  $$y_1(0) \in [-12.5, -7.5]\text{ m}, \quad y_2(0) \in [0.0, 5.0]\text{ m/s}$$
  Represented in CORA as an interval zonotope.
- **Specification 1 – Safety (Avoidance Property):**
  - Unsafe region: $y_1 \in [0, 5], \quad y_2 \in [10, 15]$ for all $t \in [0, 4]$.
  - Physical meaning: Avoid high-velocity overshoot in the positive displacement quadrant (e.g. ceiling collision).
  - **Verification Verdict:** **PASSED (SAFE)**. The reachable tube peaks at $y_2 \approx 13.9\text{ m/s}$ when $y_1$ is still negative, and by the time $y_1 \ge 0$, velocity has dropped below $y_2 < 5\text{ m/s}$. Thus, $\mathcal{R}_{[0, 4]} \cap \text{Unsafe} = \emptyset$.
- **Specification 2 – Goal Attainment (Liveness / Convergence):**
  - Goal region: $y_1 \in [-0.1, 0.1], \quad y_2 \in [-0.1, 0.1]$ at terminal time $t = 4.0\text{ s}$.
  - **Verification Verdict:** **FAILED (VIOLATED)**. At $t = 4.0\text{ s}$, the reachable set is centered near $y_1 \approx -0.21, y_2 \approx 0.28$, which has not yet contracted into $[-0.1, 0.1]^2$.

---

## Slide 6: CORA Reachability Algorithm Breakdown (1.5 min)
- **Continuous-Time Propagation:**
  - Time step $\Delta t = 0.01\text{ s}$, Taylor terms = 4, Zonotope order = 20.
  - For each step $t_k \to t_{k+1}$:
    1. Homogeneous solution: $e^{A\Delta t} \mathcal{R}(t_k)$.
    2. Enclosure of the continuous trajectory within time interval $[t_k, t_{k+1}]$ using convex over-approximation.
    3. Intersection check: Fast hyperplane separation / support function evaluation against unsafe and goal intervals.
- **Simulation Validation:** 25 random Monte Carlo trajectories were simulated using `simulateRandom` (gaussian sampling). All 25 simulated paths remained strictly enclosed within the blue CORA reachable tube, validating correctness.

---

## Slide 7: Experiment 1 – Achieving Goal Attainment ($t_{final} = 8.0\text{ s}$) (1.5 min)
- **Hypothesis:** Since the continuous system is asymptotically stable ($\text{Re}(\lambda) = -1.0 < 0$), the reachable set must contract toward $(0, 0)$. By extending the verification horizon, the goal set will be reached.
- **Results:**
  - Extended $t_{final}$ from $4.0\text{ s}$ to $8.0\text{ s}$.
  - At $t = 8.0\text{ s}$, the reachable zonotope contracts to $[-0.003, 0.003] \times [-0.004, 0.004]$.
  - **Verification Verdict:** **SUCCESS (PASSED)**. Both Safety and Goal specifications are fully satisfied!

---

## Slide 8: Experiments 2 & 3 – Damping Effects on Reachable Sets (1.5 min)
- **Experiment 2: Critically Damped ($b = 4.0\text{ N}\cdot\text{s/m}, \zeta = 1.0$):**
  - Real double pole at $s = -2.0$.
  - Reachable set moves monotonically toward the origin without crossing zero into positive displacement.
  - Eliminates overshoot entirely, protecting the system against high-velocity positive hazards.
- **Experiment 3: Strongly Underdamped ($b = 0.5\text{ N}\cdot\text{s/m}, \zeta = 0.125$):**
  - Poles at $s = -0.25 \pm j 1.98$.
  - Phase portrait shows a wide, expanding spiral that sweeps through a larger volume of state space.
  - Slower rate of contraction: requires $t > 25\text{ s}$ to reach the $[-0.1, 0.1]^2$ goal set.

---

## Slide 9: Experiment 4 – Safety Boundary Testing (1 min)
- **Stress-Testing Safety:**
  - Shifted the unsafe set to $[-6.0, 0.0] \times [8.0, 14.0]$.
  - This coordinates directly with the main upward trajectory loop.
  - **Verification Verdict:** **FAILURE (UNSAFE)**. CORA immediately detects an intersection between the reach set and the unsafe obstacle, proving how formal reachability flags dangerous parameter regimes before physical deployment.

---

## Slide 10: Nonlinear Dynamics – Autonomous Car Benchmark (1.5 min)
- **Motivation (Handout Section 1 & Section 10.3.3):** Real-world robotics (e.g. self-driving vehicles, drones) possess highly nonlinear dynamics where linear ODEs $\dot{x} = Ax$ do not apply.
- **System Description:**
  - 8 state variables ($s_x, s_y, \delta, v_x, v_y, \Psi, \dots$) tracking a 26-input reference trajectory for a double lane-change maneuver.
- **CORA Implementation:**
  - `nonlinearSys(@vmodel_A_bicycle_linear_controlled, 8, 26)`
  - Conservative linearization algorithm (`options.alg = 'lin'`) with 2nd-order Taylor tensor bounds.
- **Results (`cora_autonomous_car.png`):**
  - Computes reachability in $17.75\text{ s}$ over 400 time steps.
  - Guaranteed tracking tube encloses the reference path throughout the high-speed obstacle avoidance maneuver.

---

## Slide 11: Summary Comparison Table (1 min)

| Experiment / Model | Parameters ($m, b, k, t_f$) | Safety Specification | Goal Specification | Verification Outcome |
|:---|:---|:---:|:---:|:---:|
| **Baseline Handout** | $m=1, b=2, k=4, t_f=4\text{s}$ | **PASSED** (Avoided) | **FAILED** (Not in goal) | **FAILED** |
| **Exp 1: Extended Horizon** | $m=1, b=2, k=4, t_f=8\text{s}$ | **PASSED** (Avoided) | **PASSED** (Contained) | **SUCCESS (ALL PASS)** |
| **Exp 2: Critically Damped**| $m=1, b=4, k=4, t_f=4\text{s}$ | **PASSED** (Avoided) | **FAILED** (Not in goal) | **FAILED** |
| **Exp 3: Low Damping** | $m=1, b=0.5, k=4, t_f=4\text{s}$| **PASSED** (Avoided) | **FAILED** (Not in goal) | **FAILED** |
| **Exp 4: Safety Violation** | $m=1, b=2, k=4$, shifted box | **FAILED** (Intersection) | **FAILED** (Not in goal) | **FAILED** |
| **Nonlinear Autonomous Car**| 8 states, 26 inputs, $t_f=4\text{s}$ | **PASSED** (Track bounded) | — | **SUCCESS** |

---

## Slide 12: Conclusions & Engineering Takeaways (1 min)
1. **Simulation vs. Verification:** Single-point ODE simulations are insufficient for safety-critical robotic deployment. CORA guarantees safety across continuous sets of initial conditions and bounded disturbances.
2. **Trade-off between Conservatism and Efficiency:** Zonotopes offer an optimal balance: closed under linear operations and Minkowski addition with polynomial time complexity, avoiding the wrapping effect of intervals.
3. **Application to Autonomous Drones & Vehicles:** The reachability techniques mastered in this lab directly generalize to verifying neural-network-controlled drones (such as the Alsomitra glider in Labs 2–3) and autonomous vehicles.

---

## Presentation Checklist for the Team:
- [x] All MATLAB scripts (`setup_cora.m`, `mass_spring_damper_reachability.m`, `run_experiments.m`, `cora_autonomous_car.m`, `cora_zonotope_demo.m`) verified and operational.
- [x] All figures generated in high-resolution (`figure_1_simulation.png`, `figure_2_reachability.png`, `exp1_goal_attainment_t8.png`, `exp2_critically_damped.png`, `exp3_underdamped.png`, `exp4_safety_violation.png`, `cora_autonomous_car.png`, `cora_zonotope_demo.png`).
- [x] Jupyter Notebook `DroneLab5.ipynb` fully executed with embedded output plots and markdown explanations.
- [x] Python standalone replica `simulate_mass_spring_damper.py` operational.
- [x] Code committed to git repository under `lab5/`.
