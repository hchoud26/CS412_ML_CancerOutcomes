import hashlib
import re
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, train_test_split
from sksurv.metrics import concordance_index_censored, concordance_index_ipcw

# Shared settings so every model (Cox, RSF, XGBoost) is scored the same way
RANDOM_STATE = 42
TEST_SIZE = 0.2
TAU_DAYS = 5 * 365  # Uno's C-index is evaluated up to 5 years of follow-up
N_BOOTSTRAP = 1000

RESULTS_PATH = Path("results/model_comparison.csv")
RISK_SCORES_PATH = Path("results/test_risk_scores.csv")
MODELS_DIR = Path("results/models")


def load_split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Returns (train_df, test_df) using the shared, seeded train/test split.

    Every model must get its split from this function, called on the full cleaned dataset
    (all patients, before dropping or filtering any rows), so all models are trained and
    tested on exactly the same patients. Rows are sorted by patient barcode first, so the
    split does not depend on row order. Compare the printed fingerprint across notebooks:
    if it differs, the models were not tested on the same patients.
    """
    df = df.sort_values("bcr_patient_barcode").reset_index(drop=True)
    # Fixed seed (RANDOM_STATE): do not change it, or results stop being comparable across models
    train_df, test_df = train_test_split(
        df, test_size=TEST_SIZE, stratify=df["event"], random_state=RANDOM_STATE
    )

    test_ids = ",".join(sorted(test_df["bcr_patient_barcode"]))
    fingerprint = hashlib.sha256(test_ids.encode()).hexdigest()[:8]
    print(f"Test set: {len(test_df)} patients, fingerprint {fingerprint}")
    return train_df, test_df


def get_cv_folds(n_splits: int = 5) -> KFold:
    """Shared cross-validation folds for tuning on the training set."""
    return KFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)


def _c_indexes(y_train, y_test, risk_scores, tau) -> tuple[float, float]:
    harrell = concordance_index_censored(y_test["event"], y_test["time"], risk_scores)[0]
    uno = concordance_index_ipcw(y_train, y_test, risk_scores, tau=tau)[0]
    return harrell, uno


def evaluate_risk_scores(
    model_name: str,
    risk_scores,
    y_train,
    y_test,
    tau: float = TAU_DAYS,
    n_bootstrap: int = N_BOOTSTRAP,
) -> dict:
    """
    Scores a model's test-set risk predictions with Harrell's and Uno's C-index,
    plus 95% bootstrap confidence intervals.

    risk_scores must be oriented so that a HIGHER score means HIGHER risk of death
    (true for sksurv's Cox/RSF .predict() and XGBoost's Cox objective margin output).
    """
    risk_scores = np.asarray(risk_scores, dtype=float).ravel()
    harrell, uno = _c_indexes(y_train, y_test, risk_scores, tau)

    if harrell < 0.5:
        warnings.warn(
            f"{model_name}: Harrell's C-index is {harrell:.3f} (< 0.5). Check that higher scores mean "
            "higher risk; if the model outputs survival times or probabilities, pass their negative."
        )

    rng = np.random.default_rng(RANDOM_STATE)
    boot = []
    for _ in range(n_bootstrap):
        idx = rng.integers(0, len(y_test), len(y_test))
        try:
            boot.append(_c_indexes(y_train, y_test[idx], risk_scores[idx], tau))
        except ValueError:
            # A resample with no comparable pairs can't be scored; skip it
            continue
    boot = np.array(boot)

    harrell_low, harrell_high = np.percentile(boot[:, 0], [2.5, 97.5])
    uno_low, uno_high = np.percentile(boot[:, 1], [2.5, 97.5])

    return {
        "model": model_name,
        "harrell_c": harrell,
        "harrell_ci_low": harrell_low,
        "harrell_ci_high": harrell_high,
        "uno_c": uno,
        "uno_ci_low": uno_low,
        "uno_ci_high": uno_high,
        "tau_days": tau,
        "n_test": len(y_test),
        "n_test_events": int(y_test["event"].sum()),
        "n_bootstrap": len(boot),
    }


def save_results(result: dict, results_path: str | Path = RESULTS_PATH) -> pd.DataFrame:
    """Adds or replaces this model's row in the shared comparison table and returns the table."""
    path = Path(results_path)
    row = pd.DataFrame([result])
    if path.exists():
        table = pd.read_csv(path)
        if result["model"] in table["model"].values:
            # Replace the row in place so the table keeps its order between re-runs
            table = table.set_index("model")
            table.loc[result["model"]] = row.set_index("model").iloc[0]
            table = table.reset_index()
        else:
            table = pd.concat([table, row], ignore_index=True)
    else:
        table = row
    path.parent.mkdir(parents=True, exist_ok=True)
    table.round(4).to_csv(path, index=False)
    print(f"Saved {result['model']} results to {path}")
    return table


def save_risk_scores(
    model_name: str,
    risk_scores,
    test_df: pd.DataFrame,
    risk_scores_path: str | Path = RISK_SCORES_PATH,
) -> pd.DataFrame:
    """
    Adds or replaces this model's column of test-set risk scores (one row per test patient,
    keyed by bcr_patient_barcode) and returns the table.

    model_significance.ipynb reads this file for the paired bootstrap, so every model's scores
    must come from the same run of Notebook.ipynb on one machine. If the saved file holds a
    different set of test patients, it is replaced instead of mixed.
    """
    path = Path(risk_scores_path)
    risk_scores = np.asarray(risk_scores, dtype=float).ravel()
    barcodes = test_df["bcr_patient_barcode"].to_numpy()
    if len(risk_scores) != len(barcodes):
        raise ValueError(f"{model_name}: {len(risk_scores)} risk scores for {len(barcodes)} test patients")

    table = pd.DataFrame({"bcr_patient_barcode": barcodes})
    if path.exists():
        saved = pd.read_csv(path)
        if saved["bcr_patient_barcode"].tolist() == barcodes.tolist():
            table = saved
        else:
            warnings.warn(f"{path} holds a different test set; starting a new file.")
    table[model_name] = risk_scores

    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False)
    print(f"Saved {model_name} test risk scores to {path}")
    return table


def _model_path(model_name: str, models_dir: str | Path) -> Path:
    slug = re.sub(r"[^a-z0-9]+", "_", model_name.lower()).strip("_")
    return Path(models_dir) / f"{slug}.joblib"


def save_model(model_name: str, model, models_dir: str | Path = MODELS_DIR) -> Path:
    """
    Saves a fitted model so shap_analysis.ipynb can explain the exact model behind the
    reported C-index instead of refitting it (XGBoost and the transformer can differ
    slightly between machines).
    """
    path = _model_path(model_name, models_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path, compress=3)
    print(f"Saved {model_name} model to {path}")
    return path


def load_model(model_name: str, models_dir: str | Path = MODELS_DIR):
    """Loads a model saved by save_model in Notebook.ipynb."""
    return joblib.load(_model_path(model_name, models_dir))
