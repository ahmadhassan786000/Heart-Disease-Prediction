from pathlib import Path
import pandas as pd

def load_and_clean_data(raw_path):
    raw_path = Path(raw_path)

    if not raw_path.is_absolute():
        raw_path = (Path(__file__).resolve().parent.parent / raw_path).resolve()

    clean_path = raw_path.parent / "heart_cleaned.pkl"

    # Load cached cleaned data
    if clean_path.exists():
        print("Loading cleaned dataset...")
        return pd.read_pickle(clean_path)

    print("Cleaning raw dataset...")

    df = pd.read_csv(raw_path)

    num_cols = df.select_dtypes(include=["int64", "float64"]).columns
    for col in num_cols:
        df[col] = df[col].fillna(df[col].mean())

    obj_cols = df.select_dtypes(include=["object"]).columns
    for col in obj_cols:
        mode = df[col].mode()
        if not mode.empty:
            df[col] = df[col].fillna(mode.iloc[0])

    df = pd.get_dummies(df, drop_first=True)
    df = df.drop_duplicates()

    df.to_pickle(clean_path)

    print("Cleaned dataset saved.")

    return df