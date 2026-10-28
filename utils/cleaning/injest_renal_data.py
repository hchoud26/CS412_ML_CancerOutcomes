import pandas as pd
from pathlib import Path

def load_and_preprocess_renal_data(file_path: str | Path) -> pd.DataFrame:
    """
    Loads the TCGA Clinical Data Resource master Excel sheet, filters for
    pan-renal subtypes (KIRC, KIRP, KICH), and performs basic data cleaning
    for survival analysis.
    """
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Master file not found at {path}. Ensure TCGA-CDR-SupplementalTableS1.xlsx is placed in data/raw/")

    print(f"Loading master dataset from {path}...")
    df = pd.read_excel(path, sheet_name='TCGA-CDR')

    # Define target pan-renal cohorts
    renal_subtypes = ['KIRC', 'KIRP', 'KICH']
    
    # Filter rows matching renal subtypes
    df_renal = df[df['type'].isin(renal_subtypes)].copy()
    print(f"Filtered down to Pan-Renal cohort: {len(df_renal)} patients across subtypes: {df_renal['type'].value_counts().to_dict()}")

    # Determine exact survival time and event status column names in TCGA-CDR
    time_col = 'OS.time' if 'OS.time' in df_renal.columns else 'OS'
    event_col = 'OS' if 'OS.time' in df_renal.columns else 'OS.status'
    
    # If TCGA-CDR standard layout (OS = event status 0/1, OS.time = survival duration in days)
    if 'OS.time' in df_renal.columns and 'OS' in df_renal.columns:
        df_renal['time'] = pd.to_numeric(df_renal['OS.time'], errors='coerce')
        df_renal['event'] = pd.to_numeric(df_renal['OS'], errors='coerce')
    else:
        df_renal['time'] = pd.to_numeric(df_renal[time_col], errors='coerce')
        df_renal['event'] = pd.to_numeric(df_renal[event_col], errors='coerce')

    # Desired feature columns
    feature_cols = [
        'bcr_patient_barcode', 'type', 'age_at_initial_pathologic_diagnosis', 
        'gender', 'ajcc_pathologic_tumor_stage'
    ]
    
    # Keep available features + normalized 'time' and 'event' columns
    available_cols = [col for col in feature_cols if col in df_renal.columns] + ['time', 'event']
    df_clean = df_renal[available_cols].copy()

    # Drop rows where survival time or event status is missing or invalid
    initial_len = len(df_clean)
    df_clean = df_clean.dropna(subset=['time', 'event'])
    
    # Convert event status to integer (0 = censored, 1 = event/death)
    df_clean['event'] = df_clean['event'].astype(int)

    print(f"Cleaned dataset: Retained {len(df_clean)} patients (dropped {initial_len - len(df_clean)} invalid/missing survival entries).")
    return df_clean

if __name__ == "__main__":
    raw_data_path = Path("data/raw/TCGA-CDR-SupplementalTableS1.xlsx")
    
    try:
        df_processed = load_and_preprocess_renal_data(raw_data_path)
        
        # Define output path for processed data
        output_dir = Path("data/processed")
        output_dir.mkdir(parents=True, exist_ok=True)
        output_path = output_dir / "pan_renal_survival_clean.csv"
        
        # Save to CSV
        df_processed.to_csv(output_path, index=False)
        print(f"\nCleaned dataset successfully saved to: {output_path}")
        
        print("\nProcessed Data Preview:")
        print(df_processed.head())
        print("\nData Shape:", df_processed.shape)
        print("\nEvent Distribution (0 = Censored, 1 = Deceased):")
        print(df_processed['event'].value_counts().to_dict())
    except Exception as e:
        print(f"Error during data processing: {e}")