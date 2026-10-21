# Lab 5: Verification of Dynamical Systems

**Course:** F21ZK - Dependable and Deployable AI for Robotics  
**Course Leader:** Prof. Ekaterina Komendantskaya  
**TA:** Colin Kessler  

---

## 1. Overview & Objectives

1. **Practice specifying reachability and verification problems for continuous dynamical systems** using the **CORA** (COntinuous Reachability Analyzer) toolbox.
2. **Understand how differential equations are used in reachability analysis** of dynamical systems (converting second-order equations into first-order state-space ODEs $\dot{y} = Ay$).
3. **Analyze verification specifications**:
   - **Safety property:** Verify that all reachable states over time horizon $t \in [0, t_{final}]$ avoid an unsafe region.
   - **Goal reachability property:** Verify whether all reachable states at $t = t_{final}$ are contained within a target goal set.
4. **Experiment with system parameters** ($m, b, k$, initial sets $X_0$, and time horizon $t_{final}$) to observe when verification passes or fails.
5. **Study nonlinear dynamics** (such as the Autonomous Car reference-tracking model in CORA).
6. **Prepare graphical output** for the 15-minute group presentation on Monday, 19 October.

---

```
lab5/
├── mass_spring_damper_reachability.m   # Complete MATLAB script matching the lab handout (Figs 1 & 2)
├── run_experiments.m                 # Runs 4 parameter variation experiments (damping, horizon, safety)
├── cora_autonomous_car.m              # Nonlinear Autonomous Car double lane-change benchmark (Sec 10.3.3)
├── cora_zonotope_demo.m               # Zonotope operations: Minkowski sum, linear map, order reduction
├── setup_cora.m                       # MATLAB helper to add CORA to path & check toolboxes
├── simulate_mass_spring_damper.py     # Standalone Python simulation & reachability script
├── DroneLab5.ipynb                    # Interactive Jupyter Notebook for Lab 5 with all pre-rendered plots
├── Alsomitra_Verification_Lab5.ipynb  # Interactive Notebook applying Lab 5 reachability to Alsomitra drone
├── PRESENTATION.md                    # 15-minute slide-by-slide presentation deck (12 slides with timings)
├── alsomitra_glider_dynamics.m        # 6D nonlinear aerodynamic model of Alsomitra glider
├── run_alsomitra_local.m             # Local MATLAB script running simulations & CORA reachability
├── normalise_network.py               # Colin's script: un-normalises the Lab 3 ONNX models for CORA
├── denormalise_lab3_models.m          # Runs normalise_network.py at the start of every CORA run
├── load_lab3_controller.m             # Loads an un-normalised Lab 3 controller into CORA
├── drone_model_denorm.onnx            # Lab 3 base model, un-normalised (regenerated every run)
├── drone_model_pdt_denorm.onnx        # Lab 3 PDT model, un-normalised (regenerated every run)
├── alsomitra_reach_slice.m            # Full-flight CORA reachability for one slice of release heights
├── run_reach_parallel.sh              # Runs every slice for both controllers in parallel
├── run_alsomitra_reachability.m       # Same, one slice after another inside MATLAB
├── plot_alsomitra_reachability_lab5.m # Combines the slices into the reachable-tube figure
├── reach_results/                     # Per-slice results (tube outline, pitch and x + y bounds)
├── alsomitra_reach_tubes.png          # Full-flight reachable tubes, base vs PDT (like Colin's Fig. 7)
├── alsomitra_reach_summary.txt        # Guaranteed bounds from the reachable sets
├── alsomitra_verdicts.txt             # Verdicts computed by run_alsomitra_local.m
├── alsomitra_simulations_comparison.png # Flight trajectories (Baseline MSE vs Lab 3 PDT)
├── alsomitra_reachability_local.png   # Short (2 s) CORA reachability used for the containment check
├── figure_1_simulation.png            # Generated Figure 1 (ode45 point simulation)
├── figure_2_reachability.png          # Generated Figure 2 (CORA reachability & verification)
├── exp1_goal_attainment_t8.png        # Exp 1 plot: Extended horizon t=8s -> Verification PASSES
├── exp2_critically_damped.png         # Exp 2 plot: Critically damped (b=4) monotonic response
├── exp3_underdamped.png               # Exp 3 plot: Underdamped (b=0.5) wide oscillatory spiral
├── exp4_safety_violation.png          # Exp 4 plot: Safety breach test -> Verification FAILS
├── cora_autonomous_car.png            # 8-state nonlinear car reachability tube
├── cora_zonotope_demo.png             # Zonotope operations & reduction plot
├── docs/
│   ├── Cora2026Manual.pdf             # Official CORA 2026 Manual
│   └── Lab5_Verification_of_Dynamical_Systems.pdf  # Course Lab Handout
└── README.md
```

---

## 3. How to Set Up & Run CORA

### Where is CORA?
CORA **v2026.1.0** has been downloaded and installed at:
```bash
/home/aymon/CORA
```

### Running in MATLAB (Desktop / Local)
1. Open MATLAB.
2. In the MATLAB Command Window, run:
   ```matlab
   cd /home/aymon/Documents/CORA_Workspace/Lab5
   setup_cora
   ```
   This automatically adds `/home/aymon/CORA` and all subdirectories to your MATLAB search path and verifies toolbox dependencies.
3. Run the main verification script:
   ```matlab
   mass_spring_damper_reachability
   ```

### Running in MATLAB Online
1. Log in to [MATLAB Online](https://matlab.mathworks.com/).
2. Upload the `Lab5` folder and either upload the `CORA` folder or clone CORA using:
   ```matlab
   !git clone https://github.com/TUMcps/CORA.git
   ```
3. Add CORA to path:
   ```matlab
   addpath(genpath('CORA'));
   ```
4. Run `mass_spring_damper_reachability.m`.

### Running on University Lab Machines
Follow the instructions provided in the Canvas document *"How to make CORA work on the lab machines"*.

---

## 4. The Mass-Spring-Damper System

### Mathematical Model
Equations of motion:
$$m\ddot{x} + b\dot{x} + kx = 0$$

State space representation:
- State vector: $y = \begin{bmatrix} y_1 \\ y_2 \end{bmatrix} = \begin{bmatrix} x \\ \dot{x} \end{bmatrix}$ (position and velocity)
- First-order ODEs:
  $$\dot{y}_1 = y_2$$
  $$\dot{y}_2 = -\frac{k}{m}y_1 - \frac{b}{m}y_2$$
- Matrix form: $\dot{y} = Ay$, where:
  $$A = \begin{bmatrix} 0 & 1 \\ -\frac{k}{m} & -\frac{b}{m} \end{bmatrix} = \begin{bmatrix} 0 & 1 \\ -4 & -2 \end{bmatrix}$$
  (with base parameters $m = 1\text{ kg}$, $b = 2\text{ N}\cdot\text{s/m}$, $k = 4\text{ N/m}$).

### Baseline Verification Specifications (Handout Figure 2)
- **Initial set ($X_0$):** $y_1(0) \in [-12.5, -7.5]$, $y_2(0) \in [0, 5]$.
- **Time horizon:** $t \in [0, 4]$.
- **Unsafe set:** $y_1 \in [0, 5], y_2 \in [10, 15]$ for all $t$.
  - **Result:** **PASSED** (Reachable tube never intersects the unsafe box).
- **Goal set:** $y_1 \in [-0.1, 0.1], y_2 \in [-0.1, 0.1]$ at $t = 4$.
  - **Result:** **FAILED** (Reachable set at $t=4$ is located around $y_1 \in [-0.26, -0.13], y_2 \in [0.19, 0.36]$, which has not yet decayed into the $[-0.1, 0.1]^2$ goal region).

---

## 5. Parameter Experimentation Guide (For Your Presentation)

Experiment with modifying parameters in `mass_spring_damper_reachability.m` or `DroneLab5.ipynb`:

| Experiment | Change | Expected Effect | Verification Impact |
|---|---|---|---|
| **Goal Attainment** | Increase $t_{final} = 8.0\text{ s}$ | Oscillations decay further towards $(0,0)$. | **Goal check PASSES** (Reachable set contracts into $[-0.1, 0.1]^2$). |
| **Damping ($b$)** | Increase $b = 4.0$ (Critically damped) | Prevents overshoot; faster decay without oscillation. | Shifts phase curve; affects entry time into goal. |
| **Damping ($b$)** | Decrease $b = 0.5$ (Underdamped) | Heavy oscillations, larger spiral in $(y_1, y_2)$ space. | May come closer to unsafe regions; takes longer to reach goal. |
| **Spring ($k$)** | Increase $k = 10.0$ | Higher frequency oscillations. | Tighter spirals in phase plane. |
| **Safety Violation** | Shift $X_0$ or unsafe set | E.g., enlarge $X_0$ or move unsafe box to $[-5, 0] \times [8, 14]$. | **Safety check FAILS** (Reachable set intersects unsafe set). |

---

## 6. CORA Manual Reference & Example Locations

Refer to `docs/Cora2026Manual.pdf` and the corresponding files in `/home/aymon/CORA`:

1. **Zonotopes (Section 2.2.1.1 & 10.1.1):**
   - File: `/home/aymon/CORA/examples/manual/examples/set-representations/example_manual_example_zonotope.m`
   - Core concepts: Minkowski sum ($Z_1 + Z_2$), linear map ($A \cdot Z$), generator reduction.
2. **Intervals (Section 2.2.1.2):**
   - File: `/home/aymon/CORA/examples/manual/geometric-sets/set-representations/example_zonotope_construction.m`
3. **Linear Systems (Section 4.2.1 & 10.3.1):**
   - Files:
     - `examples/contDynamics/linearSys/example_linear_reach_01_5dim.m`
     - `examples/contDynamics/linearSys/example_linear_reach_04_adaptive.m`
4. **Nonlinear Dynamics & Autonomous Car (Section 4.2.6 & 10.3.3):**
   - File: `/home/aymon/CORA/examples/contDynamics/nonlinearSys/example_nonlinear_reach_05_autonomousCar.m`
   - Shows how continuous reachability handles nonlinear car dynamics tracking a reference trajectory (`options.uTrans`).
