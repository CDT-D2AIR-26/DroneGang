# Setup

Everyone uses their own Python 3.9 virtual environment (`.venv`) in the project root. Run the commands below one at a time. You only need to do this once.

Step 6 installs two packages on top of `requirements.txt`: `ipykernel`, so notebooks such as Lab 2 can use `.venv`, and `setuptools<81`, because `pandasgui` needs `pkg_resources`, which newer setuptools no longer includes.

- [Windows (PowerShell)](#windows-powershell)
- [macOS / Linux (Terminal)](#macos--linux-terminal)
- [Using it in VS Code](#using-it-in-vs-code)

---

## Windows (PowerShell)

**1. Install uv.** uv installs Python 3.9 for you. Skip this step if you already have uv.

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
uv venv --python 3.9 .venv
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
uv pip install -r requirements.txt "setuptools<81" ipykernel
```

**7. Check it works**

```powershell
python --version
python -c "import tensorflow as tf; print(tf.__version__)"
```

You should see `Python 3.9.x` and `2.12.0`.

**Each time you come back:**

```powershell
cd DroneGang
.venv\Scripts\Activate.ps1
```

---

## macOS / Linux (Terminal)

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
uv venv --python 3.9 .venv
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

**6. Install the packages.** This takes a few minutes.

Apple Silicon Macs (M1/M2/M3/M4), which need the `tensorflow-macos` build:

```bash
grep -v '^tensorflow' requirements.txt | uv pip install -r -
uv pip install tensorflow-macos==2.12.0 "setuptools<81" ipykernel
```

Intel Macs and Linux:

```bash
uv pip install -r requirements.txt "setuptools<81" ipykernel
```

**7. Check it works**

```bash
python --version
python -c "import tensorflow as tf; print(tf.__version__)"
```

You should see `Python 3.9.x` and `2.12.0`.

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

## When `requirements.txt` changes

After a `git pull` that changes `requirements.txt`, activate the environment and run step 6 again.

To start again from scratch, delete the `.venv` folder and repeat steps 3, 5 and 6.
