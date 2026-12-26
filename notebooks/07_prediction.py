# ==========================================
# STEP 7 - TRAFFIC CONGESTION PREDICTION
# ==========================================

import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report


# ==========================================
# 1. LOAD CLEANED DATASET
# ==========================================

DATA_PATH = "data/cleaned_master_dataset.csv"

df = pd.read_csv(DATA_PATH)

print("\n===== DATASET LOADED =====")
print("Rows:", len(df))
print("Columns:", len(df.columns))


# ==========================================
# 2. TARGET COLUMN
# ==========================================

TARGET = "congestion_level"

if TARGET not in df.columns:
    print("\nERROR: congestion_level column nahi mili.")
    print("Available columns:")
    print(df.columns.tolist())
    raise SystemExit


# ==========================================
# 3. REMOVE UNNECESSARY COLUMNS
# ==========================================

remove_columns = [
    "record_id",
    "date_time",
    TARGET
]

X = df.drop(
    columns=[c for c in remove_columns if c in df.columns]
)

y = df[TARGET]


# ==========================================
# 4. IDENTIFY NUMERICAL & CATEGORICAL COLUMNS
# ==========================================

numeric_features = X.select_dtypes(
    include=["int64", "float64", "int32", "float32"]
).columns.tolist()

categorical_features = X.select_dtypes(
    include=["object", "category", "bool"]
).columns.tolist()


print("\n===== FEATURES =====")

print("Numerical columns:")
print(numeric_features)

print("\nCategorical columns:")
print(categorical_features)


# ==========================================
# 5. PREPROCESSING
# ==========================================

numeric_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="median"))
    ]
)


categorical_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(
            handle_unknown="ignore"
        ))
    ]
)


preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, numeric_features),
        ("cat", categorical_transformer, categorical_features)
    ]
)


# ==========================================
# 6. MACHINE LEARNING MODEL
# ==========================================

model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("classifier", RandomForestClassifier(
            n_estimators=200,
            random_state=42
        ))
    ]
)


# ==========================================
# 7. TRAIN TEST SPLIT
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)


# ==========================================
# 8. TRAIN MODEL
# ==========================================

print("\n===== TRAINING MODEL =====")

model.fit(X_train, y_train)

print("Model training completed!")


# ==========================================
# 9. MODEL EVALUATION
# ==========================================

y_pred = model.predict(X_test)

accuracy = accuracy_score(
    y_test,
    y_pred
)

print("\n===== MODEL PERFORMANCE =====")
print("Accuracy:", round(accuracy * 100, 2), "%")

print("\nClassification Report:")
print(
    classification_report(
        y_test,
        y_pred,
        zero_division=0
    )
)


# ==========================================
# 10. CREATE SAMPLE DATA
# ==========================================

# Dataset ki first row ko template banaya
sample_data = X.iloc[[0]].copy()


# ==========================================
# 11. USER INPUT
# ==========================================

print("\n================================")
print("TRAFFIC CONGESTION PREDICTION")
print("================================")

print("\nEnter traffic details:")

if "vehicle_count" in sample_data.columns:
    vehicle_count = float(
        input("Vehicle Count: ")
    )
    sample_data.loc[:, "vehicle_count"] = vehicle_count


if "average_speed_kmph" in sample_data.columns:
    average_speed = float(
        input("Average Speed (km/h): ")
    )
    sample_data.loc[:, "average_speed_kmph"] = average_speed


if "heavy_vehicle_pct" in sample_data.columns:
    heavy_vehicle = float(
        input("Heavy Vehicle Percentage: ")
    )
    sample_data.loc[:, "heavy_vehicle_pct"] = heavy_vehicle


if "hour" in sample_data.columns:
    hour = int(
        input("Hour (0-23): ")
    )
    sample_data.loc[:, "hour"] = hour


# ==========================================
# 12. PREDICTION
# ==========================================

prediction = model.predict(sample_data)


# ==========================================
# 13. PREDICTION PROBABILITY
# ==========================================

probability = model.predict_proba(sample_data)

confidence = np.max(probability) * 100


# ==========================================
# 14. DISPLAY RESULT
# ==========================================

print("\n================================")
print("       PREDICTION RESULT")
print("================================")

print(
    "Predicted Congestion Level:",
    prediction[0]
)

print(
    "Prediction Confidence:",
    round(confidence, 2),
    "%"
)

print("================================")


# ==========================================
# 15. SAVE PREDICTION
# ==========================================

result = sample_data.copy()

result["predicted_congestion_level"] = prediction[0]
result["prediction_confidence"] = round(
    confidence,
    2
)

result.to_csv(
    "data/prediction_result.csv",
    index=False
)

print(
    "\nPrediction saved to:"
    " data/prediction_result.csv"
)

print("\n===== STEP 7 COMPLETED =====")