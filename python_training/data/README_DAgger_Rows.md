# DAgger_Rows.csv

States the network itself flew through, labelled with the command Colin's PID would give
there. Made by `Lab3/dagger.py` (DAgger: Ross, Gordon and Bagnell, 2011) with the Python
copy of his simulation in `Lab3/alsomitra_sim.py`, which reproduces his PID flights in
`Training_Data_680.csv`.

2,640 rows = 3 rounds x 22 flights x 40 control steps of 0.5 s. Each round trains the
Lab 3 base network on the training data plus all rows so far, flies it, and labels every
state it visits. Flights are released at the 11 training flights' heights of
`Training_Data_680.csv` (the 4 test and 2 validation heights stay unseen) and at pitch
0 (Colin's data) and -0.45 rad (Lab 5). Flights from -0.15 and -0.3 rad were tried too:
Colin's PID itself dives from there, and learning that broke property 2 (pitch up far below
the line) for every ystar.
Same 8 raw (un-normalised) columns as `Training_Data_680.csv`:

    vx, vy, omega, theta, x, y, error, e_x

`e_x` is the PID's command at the row's own state (its error history follows the flight
actually flown). Made with the PID flights' labels re-aligned the same way
(`drone_data.load_pid_flights(labels="decision")`; see below).

Why it is used: a network trained only on the expert's flights drifts in closed loop,
reaching states the expert never visited. Mean distance from the line y = -x (the PID's
goal) at 20 s, over the 4 held-out release heights:

| | released at pitch 0 | at -0.45 rad |
|---|---|---|
| base network, Lab 3 data only (`dagger.py`, round 0) | 0.04 m | 0.35 m |
| base network, with the DAgger rows (`dagger.py`, round 3) | 0.01 m | 0.03 m |
| Lab 3 notebook base network (Step 11) | 0.008 m | 0.029 m |
| Lab 3 notebook PDT network (Step 11) | 0.003 m | 0.055 m |
| Colin's PID (Step 11) | 0.004 m | 0.001 m |

The PDT network trained with them (towards Colin's envelope, 0.95 / 0.05) proves property 1
from ystar 0.25 and property 2 from 0.3 (x + y = 1, normalised; exact_bounds.py and
α,β-CROWN agree). This varies between training runs: with the same settings, three other
seeds proved both properties from 0.2-0.3.

How to check these rows (they are synthetic, so check them against Colin's own code):

- `Lab3/check_dagger_rows.m` uses only his MATLAB. Run it from the repository root with
  `matlab -batch "addpath('Lab3'); check_dagger_rows"`; it takes a few minutes. It:
  - replays every step of every flight through his `nondimfreelyfallingplate3.m`, the model
    whose output is `Training_Data_680.csv`, and requires some legal actuator command to
    reach the next row;
  - checks every label against his PID;
  - checks that the flights start from his release state at the training heights only;
  - runs a tamper test, which changing one stored value by 0.01 must fail.
- `Lab3/check_sim_vs_colin.py` flies `alsomitra_sim.py` from the release heights of his 17
  recorded flights and compares every row (within 0.01 mm).

An earlier version of these rows, and `lab5/alsomitra_glider_dynamics.m`, had the stalled
drag term as `sin(alpha^2)` instead of his `sin(alpha)^2`. The difference only showed past
the stall angle, in the first second after release (up to 0.02 in one step per flight).
Both are fixed, and the rows were regenerated.

Label timing in `Training_Data_680.csv`: `Alsomitra_Control_Simulation.m` stores the
state after each 0.5 s step with the command used during it, computed from the state
before. So each recorded label lags its state by one step. `drone_data.pid_decision_labels`
recomputes the PID's command at each row's own state from the `error` column; it equals
the next row's recorded label exactly.
