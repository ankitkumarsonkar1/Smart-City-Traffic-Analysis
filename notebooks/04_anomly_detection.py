import pandas as pd
from sklearn.ensemble import IsolationForest

# Load cleaned dataset
df = pd.read_csv("data/cleaned_master_dataset.csv")

print("===== DATA LOADED =====")
print("Rows:", len(df))
print("Columns:", len(df.columns))

# Numeric columns
numeric_features = [
    "vehicle_count",
    "average_speed_kmph",
    "heavy_vehicle_pct",
    "hour",
    "temperature_c",
    "rainfall_mm",
    "humidity_pct",
    "visibility_km",
    "accident_count"
]

# Categorical columns
categorical_features = [
    "congestion_level",
    "weather_condition",
    "road_condition",
    "road_type"
]

# Ensure numeric columns are numeric
for col in numeric_features:
    df[col] = pd.to_numeric(df[col], errors="coerce")

# Fill missing numeric values
for col in numeric_features:
    df[col] = df[col].fillna(df[col].median())

# One-hot encode categorical columns
df_encoded = pd.get_dummies(df[numeric_features + categorical_features], drop_first=True)

# Fill any remaining missing values
df_encoded = df_encoded.fillna(0)

# Isolation Forest model
model = IsolationForest(
    n_estimators=100,
    contamination=0.05,
    random_state=42
)

model.fit(df_encoded)

# Predict anomalies
df["anomaly_prediction"] = model.predict(df_encoded)
df["anomaly"] = df["anomaly_prediction"].apply(lambda x: "Anomaly" if x == -1 else "Normal")
df["anomaly_score"] = model.decision_function(df_encoded)

# Summary
print("\n===== ANOMALY SUMMARY =====")
print(df["anomaly"].value_counts())

# Show anomaly records
anomalies = df[df["anomaly"] == "Anomaly"]

print("\n===== ANOMALOUS RECORDS =====")
print(anomalies[[
    "record_id",
    "date_time",
    "road_id",
    "vehicle_count",
    "average_speed_kmph",
    "congestion_level",
    "weather_condition",
    "anomaly_score"
]].head(20))

# Save result
df.to_csv("data/anomaly_detection_results.csv", index=False)

print("\n===== STEP 4 COMPLETED =====")
print("Saved file: data/anomaly_detection_results.csv")