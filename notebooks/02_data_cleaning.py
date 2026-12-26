import pandas as pd

# ==============================
# 1. Load Master Dataset
# ==============================

df = pd.read_csv("data/master_dataset.csv")

print("===== ORIGINAL DATASET =====")
print("Rows:", df.shape[0])
print("Columns:", df.shape[1])


# ==============================
# 2. Duplicate Rows Check
# ==============================

print("\n===== DUPLICATE ROWS =====")
print("Duplicate rows:", df.duplicated().sum())

# Duplicate rows remove
df = df.drop_duplicates()


# ==============================
# 3. Date-Time Conversion
# ==============================

df["date_time"] = pd.to_datetime(
    df["date_time"],
    errors="coerce"
)


# ==============================
# 4. Missing Values Check
# ==============================

print("\n===== MISSING VALUES BEFORE CLEANING =====")
print(df.isnull().sum())


# ==============================
# 5. Numerical Columns
# ==============================

numeric_columns = [
    "vehicle_count",
    "average_speed_kmph",
    "heavy_vehicle_pct",
    "temperature_c",
    "rainfall_mm",
    "humidity_pct",
    "visibility_km",
    "accident_count"
]

for column in numeric_columns:

    if column in df.columns:

        # Convert to numeric
        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )

        # Fill missing values with median
        df[column] = df[column].fillna(
            df[column].median()
        )


# ==============================
# 6. Categorical Columns
# ==============================

categorical_columns = [
    "area",
    "road_type",
    "road_condition",
    "weather_condition",
    "congestion_level",
    "risk_level"
]

for column in categorical_columns:

    if column in df.columns:

        # Fill missing values with most common value
        df[column] = df[column].fillna(
            df[column].mode()[0]
        )


# ==============================
# 7. Remove Invalid Date Rows
# ==============================

df = df.dropna(subset=["date_time"])


# ==============================
# 8. Final Missing Values Check
# ==============================

print("\n===== MISSING VALUES AFTER CLEANING =====")
print(df.isnull().sum())


# ==============================
# 9. Final Dataset Information
# ==============================

print("\n===== CLEANED DATASET =====")
print("Rows:", df.shape[0])
print("Columns:", df.shape[1])


# ==============================
# 10. Save Cleaned Dataset
# ==============================

df.to_csv(
    "data/cleaned_master_dataset.csv",
    index=False
)

print("\n================================")
print("DATA CLEANING COMPLETED!")
print("================================")
print("Saved file:")
print("data/cleaned_master_dataset.csv")