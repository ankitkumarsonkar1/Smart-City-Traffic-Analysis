# =====================================================
# STEP 5b - CREATE 3-CLASS CONGESTION LABEL (Low / Medium / High)
# =====================================================
# The original dataset only has "Medium" and "High", so the model could
# never predict "Low". This script builds a 3-class label:
#
#   High   : original High rows (vehicle_count >= 281, peak hours)
#   Low    : vehicle_count < LOW_VEHICLE_LIMIT  AND  speed >= LOW_SPEED_MIN
#            (few vehicles + fast, free-flowing traffic)
#   Medium : everything else
#
# The original column is kept as "congestion_level_original", so this
# script is safe to run more than once.
# Run it BEFORE 06_ml_model.py:  python notebooks/05b_three_class_label.py
# =====================================================

import pandas as pd

DATA_PATH = "data/cleaned_master_dataset.csv"

LOW_VEHICLE_LIMIT = 195     # vehicles below this ...
LOW_SPEED_MIN = 40          # ... and speed (km/h) at/above this => Low

df = pd.read_csv(DATA_PATH)

if "congestion_level_original" not in df.columns:
    df["congestion_level_original"] = df["congestion_level"]

original = df["congestion_level_original"]

is_high = original == "High"
is_low = (
    (~is_high)
    & (df["vehicle_count"] < LOW_VEHICLE_LIMIT)
    & (df["average_speed_kmph"] >= LOW_SPEED_MIN)
)

df["congestion_level"] = "Medium"
df.loc[is_low, "congestion_level"] = "Low"
df.loc[is_high, "congestion_level"] = "High"

df.to_csv(DATA_PATH, index=False)

print("===== 3-CLASS LABEL CREATED =====")
print(df["congestion_level"].value_counts())
print("\nSaved to:", DATA_PATH)
