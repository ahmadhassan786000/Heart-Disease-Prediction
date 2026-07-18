from pathlib import Path

import joblib

from src.data_cleaning import load_and_clean_data
from src.eda import create_eda_charts
from src.evaluate_model import evaluate_models
from src.feature_engineering import prepare_data
from src.train_model import train_models

PROJECT_ROOT = Path(__file__).resolve().parent
DATASET_PATH = PROJECT_ROOT / "datasets" / "2022" / "heart_2022_with_nans.csv"
MODEL_PATH = PROJECT_ROOT / "models" / "heart_model.pkl"

# Load and clean dataset
df = load_and_clean_data(DATASET_PATH)
# Create EDA charts
# create_eda_charts(df)

# # Prepare features
X_train, X_test, y_train, y_test = prepare_data(df)

# # Train models
models = train_models(X_train, y_train)

# # Evaluate models
results = evaluate_models(models, X_test, y_test)

# Choose best model by highest F1 Score
best_name = max(results, key=lambda item: item[5])[0]
best_model = models[best_name]

# # Save model
MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
joblib.dump(best_model, MODEL_PATH)
print(f"\nBest model: {best_name}")
print(f"Saved model to: {MODEL_PATH}")