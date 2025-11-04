# Urology and Machine Learning

This repository contains a simple neural-network workflow for urology-related data analysis using Keras/TensorFlow. To use this project, first clone the repository, then set up the Python environment and run the script.

## Quick start

### 1) Clone the repository
Copy and paste the following, replacing REPO_URL with your repository URL if needed.

```
# Clone the repo
git clone https://github.com/istvan-knab-sztaki/urology_ml.git
# Go into the project folder
cd urology_ml
```

If this repo is already on your machine, simply `cd` into its folder.

### 2) (Optional but recommended) Create a virtual environment
macOS / Linux:
```
python3 -m venv .venv
source .venv/bin/activate
```

Windows (PowerShell):
```
python -m venv .venv
.venv\Scripts\Activate.ps1
```

### 3) Install dependencies (with virtual environment activated)
Make sure your virtual environment from step 2 is activated before installing packages.
```
pip install -r requirements.txt
```

### 4) Run the script
By default, `NN_kod.py` is set up to run the `load()` path (evaluate an existing model) from within `main()`.
```
python NN_kod.py
```

- To switch to training, open `NN_kod.py`, find the `main()` section, and change:
  - Uncomment `train()` and comment out `load()`.

## Data and model files
- Expected CSV for evaluation: `adat_1012_2_szurt.csv` (present in the repo)
- Example model file used by `load()`: `model1012_286_87.h5` (present in the repo)

Note on training: inside `train()` the script references `adat_1012_2_szurt2.csv`. If you want to train with the provided CSV without editing code, you can duplicate the file so the expected name exists:

macOS / Linux:
```
cp adat_1012_2_szurt.csv adat_1012_2_szurt2.csv
```

Windows (PowerShell / CMD):
```
copy adat_1012_2_szurt.csv adat_1012_2_szurt2.csv
```

Alternatively, edit the filename inside `train()` to match `adat_1012_2_szurt.csv`.

## Copy field
Use these quick copy blocks to get started (replace REPO_URL with your repo URL):

macOS / Linux:
```
git clone REPO_URL
cd Urology
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python NN_kod.py
```

Windows (PowerShell):
```
git clone REPO_URL
cd Urology
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python NN_kod.py
```

## Notes
- Python compatibility: TensorFlow 2.15 typically works with Python 3.9–3.11. If you use another version, you may need to adjust versions in `requirements.txt`.
- If you do not have a GPU/CUDA setup, these instructions default to CPU execution.
- If you encounter install issues, try upgrading pip: `python -m pip install --upgrade pip`.

