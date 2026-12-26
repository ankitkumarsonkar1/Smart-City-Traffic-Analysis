import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


# =====================================================
# 1. LOAD CLEANED DATASET
# =====================================================

df = pd.read_csv("data/cleaned_master_dataset.csv")

print("===== DATA LOADED =====")
print("Rows:", len(df))
print("Columns:", len(df.columns))


# =====================================================
# 2. REMOVE UNNECESSARY COLUMNS
# =====================================================

# NOTE: risk_score / risk_level are DERIVED from traffic itself and
# date / road_id / road_name etc. are identifiers or noise. Keeping them
# made the model ignore vehicle_count and always answer "Medium".
columns_to_drop = [
    "record_id",
    "date_time",
    "congestion_level_original",
    "date",
    "road_id",
    "risk_score",
    "risk_level",
    "road_name",
    "area_x",
    "area_y",
    "road_type",
    "junction",
    "road_condition",
    "temperature_c",
    "humidity_pct",
    "weather_condition",
]

df = df.drop(columns=columns_to_drop, errors="ignore")


# =====================================================
# 3. DEFINE TARGET
# =====================================================

target = "congestion_level"

X = df.drop(columns=[target])
y = df[target]


# =====================================================
# 4. REMOVE MISSING TARGET VALUES
# =====================================================

valid_rows = y.notna()

X = X[valid_rows]
y = y[valid_rows]


# =====================================================
# 5. IDENTIFY COLUMNS
# =====================================================

numeric_features = X.select_dtypes(
    include=["int64", "float64", "int32", "float32"]
).columns.tolist()

categorical_features = X.select_dtypes(
    include=["object", "category", "bool"]
).columns.tolist()


print("\n===== FEATURES =====")

print("Numeric Features:")
print(numeric_features)

print("\nCategorical Features:")
print(categorical_features)


# =====================================================
# 6. PREPROCESSING
# =====================================================

preprocessor = ColumnTransformer(
    transformers=[
        (
            "categorical",
            OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=False
            ),
            categorical_features
        )
    ],
    remainder="passthrough"
)


# =====================================================
# 7. RANDOM FOREST MODEL
# =====================================================

model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    class_weight="balanced"
)


# =====================================================
# 8. CREATE PIPELINE
# =====================================================

pipeline = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("model", model)
    ]
)


# =====================================================
# 9. TRAIN TEST SPLIT
# =====================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)


print("\n===== DATA SPLIT =====")
print("Training records:", len(X_train))
print("Testing records:", len(X_test))


# =====================================================
# 10. TRAIN MODEL
# =====================================================

print("\n===== TRAINING MODEL =====")

pipeline.fit(X_train, y_train)

print("Model training completed!")


# =====================================================
# 11. PREDICTION
# =====================================================

y_pred = pipeline.predict(X_test)


# =====================================================
# 12. ACCURACY
# =====================================================

accuracy = accuracy_score(y_test, y_pred)

print("\n===== MODEL PERFORMANCE =====")

print("Accuracy:",
      round(accuracy * 100, 2), "%")


# =====================================================
# 13. CLASSIFICATION REPORT
# =====================================================

print("\n===== CLASSIFICATION REPORT =====")

print(
    classification_report(
        y_test,
        y_pred
    )
)


# =====================================================
# 14. CONFUSION MATRIX
# =====================================================

print("\n===== CONFUSION MATRIX =====")

print(
    confusion_matrix(
        y_test,
        y_pred
    )
)


# =====================================================
# 15. SAVE MODEL
# =====================================================

joblib.dump(
    pipeline,
    "data/traffic_congestion_model.pkl"
)

print("\n===== STEP 6 COMPLETED =====")

print(
    "Model saved at: data/traffic_congestion_model.pkl"
)