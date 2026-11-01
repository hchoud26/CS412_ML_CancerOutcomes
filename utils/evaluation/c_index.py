import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, train_test_split
from sksurv.metrics import concordance_index_censored, concordance_index_ipcw

# Shared settings so every model (Cox, RSF, XGBoost) is scored the same way
RANDOM_STATE = 42
TEST_SIZE = 0.2
TAU_DAYS = 5 * 365  # Uno's C-index is evaluated up to 5 years of follow-up
N_BOOTSTRAP = 1000

SPLIT_PATH = Path("results/train_test_split.csv")
RESULTS_PATH = Path("results/model_comparison.csv")


def load_split(df: pd.DataFrame, split_path: str | Path = SPLIT_PATH) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Returns (train_df, test_df) using the shared train/test split of patient barcodes.
    The split is created once (stratified on event status) and saved, so every model
    is trained and tested on exactly the same patients.
    """
    path = Path(split_path)
    if not path.exists():
        train_ids, test_ids = train_test_split(
            df["bcr_patient_barcode"], test_size=TEST_SIZE, stratify=df["event"], random_state=RANDOM_STATE
        )
        split = pd.concat([
            pd.DataFrame({"bcr_patient_barcode": train_ids, "split": "train"}),
            pd.DataFrame({"bcr_patient_barcode": test_ids, "split": "test"}),
        ])
        path.parent.mkdir(parents=True, exist_ok=True)
        split.sort_values("bcr_patient_barcode").to_csv(path, index=False)
        print(f"Created new train/test split at {path}")

    split = pd.read_csv(path).set_index("bcr_patient_barcode")["split"]
    missing = set(df["bcr_patient_barcode"]) ^ set(split.index)
    if missing:
        raise ValueError(
            f"{len(missing)} patients differ between the data and {path}. "
            "If the cleaned dataset changed on purpose, delete the split file to regenerate it."
        )

    labels = df["bcr_patient_barcode"].map(split)
    return df[labels == "train"], df[labels == "test"]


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
        table = pd.concat([table[table["model"] != result["model"]], row], ignore_index=True)
    else:
        table = row
    path.parent.mkdir(parents=True, exist_ok=True)
    table.round(4).to_csv(path, index=False)
    print(f"Saved {result['model']} results to {path}")
    return table
