import pandas as pd
import matplotlib.pyplot as plt

# ==============================
# LOAD CLEANED DATASET
# ==============================

df = pd.read_csv("data/cleaned_master_dataset.csv")

print("===== DATASET INFORMATION =====")
print("Rows:", df.shape[0])
print("Columns:", df.shape[1])

print("\n===== COLUMNS =====")
print(df.columns.tolist())

print("\n===== FIRST 5 ROWS =====")
print(df.head())


# ==============================
# BASIC STATISTICS
# ==============================

print("\n===== NUMERICAL SUMMARY =====")
print(df.describe())


# ==============================
# VEHICLE COUNT ANALYSIS
# ==============================

print("\n===== VEHICLE COUNT =====")
print("Average vehicles:",
      df["vehicle_count"].mean())

print("Maximum vehicles:",
      df["vehicle_count"].max())

print("Minimum vehicles:",
      df["vehicle_count"].min())


# ==============================
# AVERAGE SPEED ANALYSIS
# ==============================

print("\n===== SPEED ANALYSIS =====")
print("Average speed:",
      df["average_speed_kmph"].mean())

print("Maximum speed:",
      df["average_speed_kmph"].max())

print("Minimum speed:",
      df["average_speed_kmph"].min())


# ==============================
# CONGESTION ANALYSIS
# ==============================

print("\n===== CONGESTION LEVEL =====")
print(df["congestion_level"].value_counts())


# ==============================
# WEATHER ANALYSIS
# ==============================

print("\n===== WEATHER CONDITIONS =====")
print(df["weather_condition"].value_counts())


# ==============================
# VEHICLE COUNT DISTRIBUTION
# ==============================

plt.figure(figsize=(10, 5))

plt.hist(df["vehicle_count"], bins=30)

plt.title("Vehicle Count Distribution")
plt.xlabel("Vehicle Count")
plt.ylabel("Frequency")

plt.tight_layout()
plt.show()


# ==============================
# SPEED DISTRIBUTION
# ==============================

plt.figure(figsize=(10, 5))

plt.hist(df["average_speed_kmph"], bins=30)

plt.title("Average Speed Distribution")
plt.xlabel("Average Speed (km/h)")
plt.ylabel("Frequency")

plt.tight_layout()
plt.show()


# ==============================
# CONGESTION ANALYSIS
# ==============================

df["congestion_level"].value_counts().plot(
    kind="bar",
    figsize=(8, 5)
)

plt.title("Traffic Congestion Levels")
plt.xlabel("Congestion Level")
plt.ylabel("Number of Records")

plt.tight_layout()
plt.show()


print("\n===== EDA COMPLETED =====")