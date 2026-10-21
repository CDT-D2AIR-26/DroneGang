# Training_Data_680.csv

From Colin Kessler's PhD repository, https://github.com/ckessler2/phd
(`Alsomitra_NNCS/Training_Data_680.csv`, commit df8ed2b, 17 April 2025).

17 closed-loop flights flown by his PID controller (`Alsomitra_Control_Simulation.m`):
released at 0.10-0.30 m in 12.5 mm steps, pitch 0, 20 s each, one row per 0.5 s
control step (17 x 40 = 680 rows). Raw (un-normalised) values, 8 columns:

    vx, vy, omega, theta, x, y, error, e_x

`error` is the PID's internal error signal and is not a network input. The min/max of
each column are the normalisation constants in
`matlab_simulation/data/Normalisation_Constants.csv` (used by every lab).

Why it is used: the 60k dataset (`Training_Data_Normalised.csv`) contains almost no
steady glide on the target line, which is where these flights spend most of their time.
Networks trained on the 60k data alone score R2 below 0 on these flights and fly about
1 m above the line in closed loop. `Lab3/drone_data.py` adds them to training, split by
whole flight so held-out flights stay unseen.
