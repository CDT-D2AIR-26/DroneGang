# Setup

Everyone uses their own Python 3.11 virtual environment (`.venv`) in the project root. Run the commands below one at a time. You only need to do this once.

Why 3.11: Lab 3's verification tools need it. Vehicle has no Python 3.9 build, vibecheck needs 3.10 or newer, and Marabou has no 3.12 build. If you have an older 3.9 `.venv`, delete it and follow these steps again.

Step 6 installs `requirements.txt` with an override file (`requirements-overrides.txt`). `tf2onnx` declares an old `protobuf` it does not really need, and TensorFlow 2.18 breaks with the newest one, so the override pins the version that works. It also installs `setuptools<81`, because `pandasgui` needs `pkg_resources`, which newer setuptools no longer includes.

- [Windows (PowerShell)](#windows-powershell)
- [macOS / Linux (Terminal)](#macos--linux-terminal)
- [Using it in VS Code](#using-it-in-vs-code)
- [Optional: α,β-CROWN](#optional-αβ-crown-lab-3s-third-verifier)
- [Lab 5: MATLAB and CORA](#lab-5-matlab-and-cora)

---

## Windows (PowerShell)

**Lab 3 note:** Marabou (one of Lab 3's verifiers) has no Windows build. Everything else works in Windows, including Lab 3's training and its vibecheck checks; the Marabou cells print a message and skip. To run Marabou too, install WSL (`wsl --install` in an administrator PowerShell, then restart), open **Ubuntu**, and follow the [macOS / Linux](#macos--linux-terminal) steps inside it.

**1. Install uv.** uv installs Python 3.11 for you. Skip this step if you already have uv.

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

Close PowerShell and open a new window before continuing.

**2. Clone the repo**

```powershell
git clone https://github.com/CDT-D2AIR-26/DroneGang.git
cd DroneGang
```

**3. Create the environment**

```powershell
uv venv --python 3.11 .venv
```

**4. Stop git from tracking the environment folder**

```powershell
Add-Content .git\info\exclude ".venv/"
```

**5. Activate the environment**

```powershell
.venv\Scripts\Activate.ps1
```

Your prompt should now start with `(.venv)`. If PowerShell says running scripts is disabled, run this once and then repeat step 5:

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

**6. Install the packages.** This takes a few minutes.

```powershell
uv pip install -r requirements.txt --override requirements-overrides.txt "setuptools<81"
```

**7. Check it works**

```powershell
python --version
python -c "import tensorflow as tf; print(tf.__version__)"
```

You should see `Python 3.11.x` and `2.18.1`.

**Each time you come back:**

```powershell
cd DroneGang
.venv\Scripts\Activate.ps1
```

---

## macOS / Linux (Terminal)

These steps work on Linux and Apple Silicon Macs (M1/M2/M3/M4, macOS 14 or newer). Intel Macs are not supported: TensorFlow 2.18 has no Intel Mac build.

**1. Install uv.** Skip this step if you already have uv.

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Close Terminal and open a new window before continuing.

**2. Clone the repo**

```bash
git clone https://github.com/CDT-D2AIR-26/DroneGang.git
cd DroneGang
```

**3. Create the environment**

```bash
uv venv --python 3.11 .venv
```

**4. Stop git from tracking the environment folder**

```bash
echo ".venv/" >> .git/info/exclude
```

**5. Activate the environment**

```bash
source .venv/bin/activate
```

Your prompt should now start with `(.venv)`.

**6. Install the packages.** This takes a few minutes. On Linux this downloads the CUDA build of PyTorch (several GB, used by vibecheck). Lab 3 runs vibecheck on the CPU, so you can install the smaller CPU build first with `uv pip install torch --index-url https://download.pytorch.org/whl/cpu`.

```bash
uv pip install -r requirements.txt --override requirements-overrides.txt "setuptools<81"
```

**7. Check it works**

```bash
python --version
python -c "import tensorflow as tf; print(tf.__version__)"
```

You should see `Python 3.11.x` and `2.18.1`.

**Each time you come back:**

```bash
cd DroneGang
source .venv/bin/activate
```

---

## Using it in VS Code

1. Install the **Python** and **Jupyter** extensions.
2. Open the `DroneGang` folder.
3. For notebooks such as `Lab2/CV.ipynb`, click **Select Kernel** (top right), choose **Python Environments**, then **.venv**.
4. For scripts, press `Ctrl+Shift+P` (`Cmd+Shift+P` on Mac), choose **Python: Select Interpreter**, then pick **.venv**.

## Optional: α,β-CROWN (Lab 3's third verifier)

Lab 3 also checks its networks with [α,β-CROWN](https://github.com/Verified-Intelligence/alpha-beta-CROWN), the winner of VNN-COMP 2021-2026. It needs its own environment (PyTorch 2.11 and NumPy 2), so it lives outside this repo. Without it, Lab 3 prints a message and skips those checks. It runs on Linux, WSL or macOS, and fastest on an NVIDIA GPU.

```bash
mkdir -p ~/tools && cd ~/tools
git clone --recursive https://github.com/Verified-Intelligence/alpha-beta-CROWN.git
cd alpha-beta-CROWN
uv sync --extra cu130
```

`cu130` is for an NVIDIA driver that supports CUDA 13 (`nvidia-smi` shows the version); use `cu128` or `cu126` for older drivers, or `cpu` without an NVIDIA GPU. Check that it works:

```bash
.venv/bin/python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

Lab 3 looks for it in `~/tools/alpha-beta-CROWN`. To keep it somewhere else, set `ABCROWN_DIR` to that folder before starting Jupyter.

## Lab 5: MATLAB and CORA

Lab 5's reachability runs in MATLAB (we used R2026a), with:

- the Symbolic Math, Optimization, and Statistics and Machine Learning toolboxes, which CORA needs;
- the Deep Learning Toolbox and its **Deep Learning Toolbox Converter for ONNX Model Format** add-on, which CORA uses to read the Lab 3 networks;
- [CORA](https://github.com/TUMcps/CORA) v2026.1.0. `lab5/setup_cora.m` looks for it in `~/CORA`, `~/Documents/CORA`, or a `CORA` folder next to or inside the repository, and otherwise uses a copy already on the MATLAB path.

Every Lab 5 run first rebuilds the CORA versions of the Lab 3 networks with `lab5/normalise_network.py`, using the `.venv` Python, so set up the Python environment above first. `lab5/run_reach_parallel.sh` needs bash (Linux, macOS or WSL); if `matlab` is not on your `PATH`, set `MATLAB` to its full path. The commands are in Part 6 of the [Lab 5 notebook](lab5/Alsomitra_Verification_Lab5.ipynb).

## When `requirements.txt` changes

After a `git pull` that changes `requirements.txt`, activate the environment and run step 6 again.

To start again from scratch, delete the `.venv` folder and repeat steps 3, 5 and 6.
