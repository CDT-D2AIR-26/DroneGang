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
goal) at 20 s, over the 4 held-out release heights, released at pitch 0 / -0.45 rad
(Lab 3 notebook, Step 11):

| | Lab 3 data | with DAgger rows |
|---|---|---|
| base network | 0.07 / 0.26 m | 0.004 / 0.018 m |
| PDT network | 0.16 / 0.26 m | 0.023 / 0.044 m |
| Colin's PID | | 0.004 / 0.001 m |

The PDT network trained with them proves property 1 from ystar 0.35 and property 2 from
0.95 (x + y = 1, normalised; exact_bounds.py and Marabou agree); without them, 0.5 and 0.45.

Label timing in `Training_Data_680.csv`: `Alsomitra_Control_Simulation.m` stores the
state after each 0.5 s step with the command used during it, computed from the state
before. So each recorded label lags its state by one step. `drone_data.pid_decision_labels`
recomputes the PID's command at each row's own state from the `error` column; it equals
the next row's recorded label exactly.
