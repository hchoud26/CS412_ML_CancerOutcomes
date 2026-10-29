# CS412_ML_CancerOutcomes
Accurate survival time and mortality risk estimation is critical for post-diagnosis treatment planning and clinical trial stratification. This project addresses the challenge of predicting overall patient survival time and hazard ratios using patient demographic, diagnostic staging, and clinical features sourced from The Cancer Genome Atlas.



## 🚀 Quick Start & Installation

Do not use standard `pip install` or `conda` commands. Follow the platform-specific steps below to install `uv` and spin up your environment.

### 1. Install uv

#### 🪟 Windows (PowerShell)
Open a standard Windows PowerShell terminal and run:
```powershell
winget install --id=astral-sh.uv -e
```
*Note: Once installation finishes, **completely close and restart your terminal** to refresh system paths.*

#### 🍏 macOS (Terminal)
Open your terminal and use Homebrew:
```bash
brew install uv
```

---

### 2. Project Workspace Setup

Navigate into your cloned repository directory. The tracking layout must be initialized exactly matching the repository state.

#### Define the Project App Structure
If setting up a fresh directory layout from scratch, run:
```bash
uv init --name CS412_ML_CancerOutcomes --app
```

#### Pin the Python Environment
We target **Python 3.11** for stable data science library optimization and model compilation:
```bash
uv python pin 3.11
```
*(If Python 3.11 is missing from your system, `uv` automatically downloads and isolates it locally in less than 2 seconds).*

---

### 3. Synchronize Dependencies (`uv sync`)

To spin up your local virtual environment and ensure your packages match the master blueprint exactly, run:
```bash
uv sync
```

**What this does behind the scenes:**
- Creates a local, isolated, and anonymous virtual environment folder named `.venv/` inside your project root.
- Synchronizes every framework declared in `pyproject.toml` and locked down by `uv.lock`.
- Automatically deletes or prunes unused libraries from your environment to match upstream Git updates cleanly.

---

### 4. Adding or Modifying Libraries

If your specific development path requires adding additional analytic tools, do not edit `pyproject.toml` manually. Use the declarative `add` interface:
```bash
uv add package_name
```
*Example for dashboard customization and notebooks:*
```bash
uv add plotly jupyter
```
This updates the package manifest automatically, resolves background dependency matrices, and updates the `uv.lock` file instantly.

---

## 💻 Running the Application Workflow

Because `uv` operates dynamically without global environment switching hurdles, you run all application scripts or analytics interfaces cleanly through the `uv run` layer.

#### To execute a baseline Python script:
```bash
uv run python train_model.py
```

#### To spin up the interactive Streamlit UI dashboard interface:
```bash
uv run streamlit run app.py
```

---

## 📓 Running Jupyter Notebooks & Selecting the Kernel

If you are used to Conda, selecting a kernel in `uv` follows the exact same workflow—the kernel interpreter simply lives locally inside your project's `.venv/` folder.

### Selecting the Kernel in VS Code (Cell-by-Cell Execution)
1. Open your project folder in **VS Code**.
2. Open your `.ipynb` notebook file.
3. In the top-right corner of the notebook editor, click **Select Kernel** (it may say *No Kernel* or show a default Python version).
4. Click **Python Environments...** from the dropdown menu.
5. Select the interpreter labeled **`.venv (UI_Health_CS412_ML_CancerOutcomes)`** or pointing directly to `.\.venv\Scripts\python.exe` (Windows) or `./.venv/bin/python` (macOS).

Once selected, you can click into any individual code cell or highlight specific lines and press `Shift + Enter` to run them instantly using your isolated `uv` environment.

### Running Notebooks via Terminal
If you prefer using the browser-based Jupyter Notebook dashboard:
```bash
uv run jupyter notebook
```
`uv` automatically binds your project's local dependencies to the notebook session behind the scenes.

---

## 🔌 Activating the Environment (Optional)

You do **not** need to activate the environment to run code when using `uv run`. However, if you prefer a traditional terminal workflow where the environment prompt stays locked onto the command line, run:

#### 🪟 Windows (PowerShell)
```powershell
.venv\Scripts\Activate.ps1
```

#### 🍏 macOS / Linux
```bash
source .venv/bin/activate
```

*To leave the virtual environment at any time, simply type `deactivate`.*

---

## 🔒 Source Control & Data Integrity (`.gitignore`)

- **Virtual Environments:** The `.venv/` folder contains local binaries and machine-specific cache files. It is strictly banned from source tracking via `.gitignore`.
- **Lock Files:** You **MUST** commit both `pyproject.toml` and `uv.lock` changes to your branch.
- **Patient & Training Datasets:** To respect privacy guidelines and repository size constraints, all `.csv`, `.xlsx`, and binary `.pkl` pipeline export files are excluded from tracking. Ensure your training data is stored safely inside your local directory structure without committing it.

---

## 📥 Data Acquisition & Directory Setup

To ensure data integrity and avoid committing large files to git, raw data files are kept in a local `data/` directory that is excluded via `.gitignore`.

### 1. Download the Dataset

1. Visit the [NCI Genomic Data Commons PanCanAtlas Publications Page](https://gdc.cancer.gov/about-data/publications/pancanatlas).
2. Scroll to the **Supplemental Data** section.
3. Download the harmonized clinical outcome file:
   - **Filename:** `TCGA-CDR-SupplementalTableS1.xlsx`
   - **Description:** TCGA-Clinical Data Resource (CDR) Outcome (Liu et al., 2018)

---

### 2. Directory Structure

Create the following directory layout in your local repository root:

```text
.
├── data/
│   └── raw/
│       └── TCGA-CDR-SupplementalTableS1.xlsx   <-- Place downloaded file here
├── docs/
│   └── background_and_motivation.md
├── notebooks/
│   └── 01_data_ingestion.ipynb
├── .gitignore
└── README.md
```

---

### 3. Git Ignore Verification

Ensure your local `.gitignore` file includes the `data/` folder so raw datasets are not pushed to GitHub:

```gitignore
# Ignore raw and processed data directories
data/
```
