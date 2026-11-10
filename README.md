# DroneGang

F21ZK group coursework (Heriot-Watt). Across Labs 2-5 we re-implement Colin Kessler's case study
[Neural Network Verification for Gliding Drone Control](https://link.springer.com/chapter/10.1007/978-3-031-99991-8_9)
(SAIV 2025; code: [ckessler2/SAIV_2025_Alsomitra](https://github.com/ckessler2/SAIV_2025_Alsomitra)):
train a neural-network controller for a small gliding drone inspired by *Alsomitra macrocarpa* seeds,
prove properties of the network, and check whole flights with reachability analysis.

The controller reads the drone's state (`vx, vy, omega, theta, x, y`) and sets `e_x`, the position of
its centre of mass, which pitches it up or down. Its goal is to glide along a target line.

## Where to start

| | |
|---|---|
| Set up Python, Vehicle, Marabou (and optionally α,β-CROWN), and MATLAB with CORA for Lab 5 | [SETUP.md](SETUP.md) |
| Lab 3: training and verifying the networks | [Lab3/DroneLab3.ipynb](Lab3/DroneLab3.ipynb) (contents table at the top) |
| Lab 5: reachability of whole flights in CORA | [lab5/Alsomitra_Verification_Lab5.ipynb](lab5/Alsomitra_Verification_Lab5.ipynb) |
| The synthetic DAgger training rows, and how to check them | [python_training/data/README_DAgger_Rows.md](python_training/data/README_DAgger_Rows.md) |

## Current results

From the training run of 30 Oct 2026. Retraining on the same machine gives the same models; property
results vary between training seeds.

**Lab 3.** Properties 1-2 give the critical `y*`: the smallest distance from the target line at
which the property is proved, lower is better. They are measured from `x + y = 1` in normalised units
(the line Colin asked us to use), and in brackets in Colin's paper units (chord lengths from `y = -x`,
from `python Lab3/paper_units.py Lab3/<model>.onnx`).
"-" means not proved at any distance. Properties 1-2 are proved by the exact solver and, independently,
by α,β-CROWN; they agree everywhere except where marked. Property 3 fails for every model. The distance
from the line is the mean after 20 s, from 4 held-out release heights, released at pitch 0 / -0.45 rad.

| Model | Test R² | Property 1 (pitch down far above) | Property 2 (pitch up far below) | Distance from the line at 20 s |
|---|---|---|---|---|
| Base | 0.9965 | - | - | 0.008 / 0.029 m |
| Adversarial | 0.980 | - | - | 0.034 / 0.100 m |
| Position-aware | 0.911 | - | 0.85 (35) | 0.059 / 0.163 m |
| Envelope examples | 0.995 | - | 1.0 (40) | 0.004 / 0.020 m |
| PDT | 0.963 | 0.25 (14) | 0.3 (10) | 0.003 / 0.055 m |
| PDT + envelope examples | 0.988 | 0.15 (11) | 0.2* (7) | 0.003 / 0.066 m |
| Colin's PID controller | | | | 0.004 / 0.001 m |

\* α,β-CROWN's. The exact solver proves 0.25 and did not decide 0.2 within its 700 s limit.

For comparison, Colin's paper (Table 1) proves property 1 from 27 chord lengths at best. Its property 2
value, 42, is beyond the edge of the input range (41.2 chord lengths below the line), so no input
qualifies and nothing is proved there. Both PDT networks prove property 1 closer to the line than that
(14 and 11), and property 2 from 10 and 7.

**Lab 5.** CORA, with Colin's settings, on the base and PDT networks released at 0.10-0.30 m: every
flight is guaranteed to end within +0.1 to +2.7 cm (base) and -1.5 to +2.4 cm (PDT) of the line at
20 s. Colin's goal is within 14 cm. In 30 s simulations released nose-down (-0.45 rad), the base
network ends within 2 cm of the line, but PDT drifts above it and ends up to 17 cm off, outside the
goal. Both networks briefly pitch past -0.93 rad after release, outside the pitch band.

## Repository layout

| Folder | What it holds | From |
|---|---|---|
| `Lab2/` | Lab 2: the data, base and adversarial training (`DroneLab2.ipynb`), and the course's MNIST example (`CV.ipynb`) | us |
| `Lab3/` | Lab 3 (and workbook Lab 4): training, property-driven training, DAgger, verification with Vehicle, Marabou, vibecheck, α,β-CROWN (`abcrown_check.py`) and an exact solver (`exact_bounds.py`; `paper_units.py` for Colin's units), closed-loop flights (`alsomitra_sim.py`), the trained models (`.onnx`) and checks against Colin's code (`check_dagger_rows.m`, `check_sim_vs_colin.py`) | us |
| `lab5/` | Lab 5: CORA reachability on the Lab 3 networks (`Alsomitra_Verification_Lab5.ipynb`, `alsomitra_reach_slice.m`, `run_reach_parallel.sh`), plus the workbook's own exercises (mass-spring-damper in `DroneLab5.ipynb`, car, zonotope demo; notes in `lab5/README.md`) | us |
| `python_training/` | Colin's training code, models and data, plus his PID flights and our DAgger rows in `data/` | Colin, with changes (below) |
| `matlab_simulation/` | Colin's MATLAB drone model, PID simulation and normalisation constants | Colin |
| `vehicle_verification/` | Colin's Vehicle specifications and the models from his paper | Colin |
| `cora_reachability/` | Colin's CORA scripts and figures | Colin |
| `docs/`, `Figures/` | Colin's paper, slides and figures, and his [original README](docs/SAIV_README.md) | Colin |

Branches: `main` is the current work. `lab3-experimental` holds Aymon's earlier version of Lab 3,
kept as he left it.

## What is Colin's and what we changed

Colin's repository was copied in by the first commit (`e4d4f08`, 23 Sep 2026). Checked on 10 Nov 2026
against his repository's current version (`e9f6f1c`), every copied file is still identical to his
except these:

- `README.md`, `requirements.txt` and `.gitignore` are ours. His README is kept as
  [docs/SAIV_README.md](docs/SAIV_README.md), with a note at the top and its two image paths fixed for
  that folder; the requirements are for our Python 3.11 environment ([SETUP.md](SETUP.md)).
- `python_training/data/Training_Data_Normalised.csv` was replaced (`7e8c5b2`) by the filtered 60k
  dataset Colin sent us (his `Training_Data_3.csv`, from his improved controller). The file of this
  name in his repository has 360 rows.
- `python_training/models/final_base_model_norm.onnx` and `final_adversarial_model_0.005.onnx` were
  overwritten in the same commit. They match no version in Colin's repositories, so they are not his
  models. Labs 3 and 5 do not use them.
- `python_training/data_handler.py` and `Export_IDX.py`: the data split is grouped by flight state, so
  copies of a test state cannot leak into training.

His `python_training/Orange/` folder was added after our copy (28 Sep 2026) and is not included.

Added to Colin's folders:

- `python_training/data/Training_Data_680.csv`: Colin's 17 PID flights, identical to
  `Alsomitra_NNCS/Training_Data_680.csv` in his PhD repository.
  [README](python_training/data/README_Training_Data_680.md).
- `python_training/data/DAgger_Rows.csv`: synthetic rows made by us (`Lab3/dagger.py`), checked
  against Colin's own MATLAB model by `Lab3/check_dagger_rows.m`.
  [README](python_training/data/README_DAgger_Rows.md).

Our versions of Colin's code in our own folders:

- `lab5/normalise_network.py`: his `python_training/normalise_network.py`, reading the tensor names
  from the model and converting both Lab 3 networks.
- `lab5/alsomitra_glider_dynamics.m`: his drone model `nondimfreelyfallingplate3.m` for angles of
  attack between -90° and 0, the same case his CORA model `nondimfreelyfallingplate3_reduced.m` uses.
  `Lab3/alsomitra_sim.py` is a Python port of it, with his PID.
- `Lab3/robustness.vcl`: the properties of his `vehicle_verification/property_verification/Alsomitra.vcl`,
  written around the line `x + y = 1`.

Generated files (`__pycache__`, Vehicle's `.vclo` caches, virtual environments, CORA logs) are not
tracked.
