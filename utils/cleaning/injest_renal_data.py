from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ID_COL = "bcr_patient_barcode"
TARGET_COLS = ["time", "event"]
AGE_COL = "age_at_initial_pathologic_diagnosis"
CAT_COLS = ["type", "gender", "ajcc_pathologic_tumor_stage"]
RENAL_SUBTYPES = ["KIRC", "KIRP", "KICH"]


def get_feature_columns(df: pd.DataFrame) -> list[str]:
    """Returns predictor columns excluding patient ID, fold helper, and survival targets."""
    excluded = {ID_COL, "fold", *TARGET_COLS}
    return [c for c in df.columns if c not in excluded]


def build_preprocessor(feature_cols: list[str] | None = None) -> ColumnTransformer:
    """
    Builds a leak-free preprocessor that imputes missing age via median, scales
    age, and imputes/one-hot encodes categorical predictors. Fit strictly on
    each training fold or on df_train.
    """
    cols = set(feature_cols) if feature_cols is not None else {AGE_COL, *CAT_COLS}
    age_present = [AGE_COL] if AGE_COL in cols else []
    cat_present = [c for c in CAT_COLS if c in cols]

    transformers = []
    if age_present:
        age_pipe = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]
        )
        transformers.append(("age", age_pipe, age_present))

    if cat_present:
        cat_pipe = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]
        )
        transformers.append(("cat", cat_pipe, cat_present))

    return ColumnTransformer(transformers=transformers, remainder="drop")


def make_survival_target(df: pd.DataFrame) -> np.ndarray:
    """Creates a structured (event, time) array for scikit-survival models."""
    events = df["event"].astype(bool).to_numpy()
    times = df["time"].astype(float).to_numpy()
    return np.array(
        [(e, t) for e, t in zip(events, times)],
        dtype=[("event", "?"), ("time", "<f8")],
    )


def get_stratified_cv_folds(
    df_train: pd.DataFrame,
    n_splits: int = 5,
    random_state: int = 42,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """
    Generates deterministic (train_idx, val_idx) index pairs stratified by
    composite (type, event) across df_train. Calling this with identical
    arguments yields the exact same folds in every model script.
    """
    strata = df_train["type"].astype(str) + "_" + df_train["event"].astype(str)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    return list(skf.split(df_train, strata))


def load_and_preprocess_renal_data(
    file_path: str | Path,
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Loads TCGA-CDR master Excel sheet, filters for pan-renal subtypes
    (KIRC, KIRP, KICH), drops rows with missing survival endpoints while keeping
    missing ages for model-side median imputation, validates event labels and
    composite strata counts, and performs a single stratified 80/20 split.
    """
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Master file not found at {path}. Ensure TCGA-CDR-SupplementalTableS1.xlsx is placed in data/raw/"
        )

    print(f"Loading master dataset from {path}...")
    df = pd.read_excel(path, sheet_name="TCGA-CDR")

    # Filter rows matching target pan-renal subtypes
    df_renal = df[df["type"].isin(RENAL_SUBTYPES)].copy()
    print(
        f"Filtered down to Pan-Renal cohort: {len(df_renal)} patients across subtypes: "
        f"{df_renal['type'].value_counts().to_dict()}"
    )

    # Normalize overall survival time and event indicator columns
    time_col = "OS.time" if "OS.time" in df_renal.columns else "OS"
    event_col = "OS" if "OS.time" in df_renal.columns else "OS.status"

    if "OS.time" in df_renal.columns and "OS" in df_renal.columns:
        df_renal["time"] = pd.to_numeric(df_renal["OS.time"], errors="coerce")
        df_renal["event"] = pd.to_numeric(df_renal["OS"], errors="coerce")
    else:
        df_renal["time"] = pd.to_numeric(df_renal[time_col], errors="coerce")
        df_renal["event"] = pd.to_numeric(df_renal[event_col], errors="coerce")

    if AGE_COL in df_renal.columns:
        df_renal[AGE_COL] = pd.to_numeric(df_renal[AGE_COL], errors="coerce")

    # Preserve clean schema order: ID, subtype, age, gender, stage, time, event
    ordered_cols = [
        ID_COL,
        "type",
        AGE_COL,
        "gender",
        "ajcc_pathologic_tumor_stage",
        *TARGET_COLS,
    ]
    available_cols = [col for col in ordered_cols if col in df_renal.columns]
    df_clean = df_renal[available_cols].copy()

    # Drop only rows where survival time or event status is missing/invalid
    initial_len = len(df_clean)
    df_clean = df_clean.dropna(subset=TARGET_COLS)

    # Guardrail 1: Validate binary event values before casting to int
    valid_events = set(df_clean["event"].unique())
    if not valid_events.issubset({0, 1, 0.0, 1.0}):
        raise ValueError(f"Unexpected event values found: {valid_events}. Expected only 0/1.")
    df_clean["event"] = df_clean["event"].astype(int)

    missing_age_count = int(df_clean[AGE_COL].isna().sum()) if AGE_COL in df_clean.columns else 0
    print(
        f"Cleaned dataset: Retained {len(df_clean)} patients "
        f"(dropped {initial_len - len(df_clean)} missing/invalid survival entries; "
        f"{missing_age_count} rows keep missing age for model-side median imputation)."
    )

    # Guardrail 2: Verify every (type, event) stratum has at least 2 samples
    strata_counts = df_clean.groupby(["type", "event"], observed=False).size()
    print("\nComposite Strata Counts (type x event):")
    print(strata_counts.to_dict())
    if (strata_counts < 2).any():
        raise ValueError(
            "One or more (type, event) strata have fewer than 2 samples for stratified splitting."
        )

    # Single stratified 80/20 split on composite (type, event)
    strata = df_clean["type"].astype(str) + "_" + df_clean["event"].astype(str)
    df_train, df_test = train_test_split(
        df_clean,
        test_size=test_size,
        random_state=random_state,
        stratify=strata,
    )
    df_train = df_train.reset_index(drop=True)
    df_test = df_test.reset_index(drop=True)

    print(f"\nStratified Split Complete (seed={random_state}):")
    print(f" - Train set: {len(df_train)} samples ({len(df_train)/len(df_clean):.1%})")
    print(f" - Test set:  {len(df_test)} samples ({len(df_test)/len(df_clean):.1%})")

    # Guardrail 3: Log explicit column roles
    predictor_features = get_feature_columns(df_train)
    print("\nPipeline Column Assignments:")
    print(f" - Patient ID (track only): '{ID_COL}'")
    print(f" - Survival Targets:        {TARGET_COLS}")
    print(f" - Model Features (X):      {predictor_features}")

    return df_clean, df_train, df_test


if __name__ == "__main__":
    raw_data_path = Path("data/raw/TCGA-CDR-SupplementalTableS1.xlsx")

    try:
        df_full, df_train, df_test = load_and_preprocess_renal_data(
            raw_data_path,
            test_size=0.2,
            random_state=42,
        )

        output_dir = Path("data/processed")
        output_dir.mkdir(parents=True, exist_ok=True)

        df_full.to_csv(output_dir / "pan_renal_survival_clean.csv", index=False)
        df_train.to_csv(output_dir / "train_pan_renal.csv", index=False)
        df_test.to_csv(output_dir / "test_pan_renal.csv", index=False)

        print(f"\nFiles successfully exported to {output_dir}:")
        print(" - pan_renal_survival_clean.csv")
        print(" - train_pan_renal.csv")
        print(" - test_pan_renal.csv")
    except Exception as exc:
        print(f"Error during data processing: {exc}")