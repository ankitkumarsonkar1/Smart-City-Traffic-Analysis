import pandas as pd
import matplotlib.pyplot as plt

# Load anomaly detection results
df = pd.read_csv("data/anomaly_detection_results.csv")

print("===== ANOMALY DATA LOADED =====")
print("Rows:", len(df))
print("Columns:", len(df.columns))

# Convert date_time to datetime
df["date_time"] = pd.to_datetime(df["date_time"])

# =====================================================
# GRAPH 1: Normal vs Anomaly
# =====================================================

plt.figure(figsize=(7, 5))

df["anomaly"].value_counts().plot(kind="bar")

plt.title("Normal vs Anomaly Records")
plt.xlabel("Record Type")
plt.ylabel("Number of Records")
plt.xticks(rotation=0)
plt.tight_layout()

plt.savefig("data/normal_vs_anomaly.png")
plt.show()


# =====================================================
# GRAPH 2: Vehicle Count - Anomaly Detection
# =====================================================

plt.figure(figsize=(10, 6))

normal = df[df["anomaly"] == "Normal"]
anomaly = df[df["anomaly"] == "Anomaly"]

plt.scatter(
    normal["date_time"],
    normal["vehicle_count"],
    label="Normal",
    alpha=0.5
)

plt.scatter(
    anomaly["date_time"],
    anomaly["vehicle_count"],
    label="Anomaly",
    marker="x",
    s=60
)

plt.title("Vehicle Count Anomaly Detection")
plt.xlabel("Date and Time")
plt.ylabel("Vehicle Count")
plt.legend()
plt.xticks(rotation=45)
plt.tight_layout()

plt.savefig("data/vehicle_count_anomalies.png")
plt.show()


# =====================================================
# GRAPH 3: Average Speed - Anomaly Detection
# =====================================================

plt.figure(figsize=(10, 6))

plt.scatter(
    normal["date_time"],
    normal["average_speed_kmph"],
    label="Normal",
    alpha=0.5
)

plt.scatter(
    anomaly["date_time"],
    anomaly["average_speed_kmph"],
    label="Anomaly",
    marker="x",
    s=60
)

plt.title("Average Speed Anomaly Detection")
plt.xlabel("Date and Time")
plt.ylabel("Average Speed (km/h)")
plt.legend()
plt.xticks(rotation=45)
plt.tight_layout()

plt.savefig("data/speed_anomalies.png")
plt.show()


# =====================================================
# GRAPH 4: Congestion Level Distribution
# =====================================================

plt.figure(figsize=(7, 5))

df["congestion_level"].value_counts().plot(kind="bar")

plt.title("Congestion Level Distribution")
plt.xlabel("Congestion Level")
plt.ylabel("Number of Records")
plt.xticks(rotation=0)
plt.tight_layout()

plt.savefig("data/congestion_distribution.png")
plt.show()


# =====================================================
# ANOMALY SUMMARY
# =====================================================

print("\n===== ANOMALY SUMMARY =====")

print(
    df["anomaly"].value_counts()
)

print("\nTotal Anomalies:",
      len(df[df["anomaly"] == "Anomaly"]))

print("Total Normal Records:",
      len(df[df["anomaly"] == "Normal"]))


# =====================================================
# TOP ANOMALOUS RECORDS
# =====================================================

print("\n===== TOP ANOMALOUS RECORDS =====")

print(
    anomaly[
        [
            "record_id",
            "date_time",
            "road_id",
            "vehicle_count",
            "average_speed_kmph",
            "congestion_level",
            "anomaly_score"
        ]
    ]
    .sort_values("anomaly_score")
    .head(10)
)


print("\n===== STEP 5 COMPLETED =====")

print("Graphs saved in data folder:")
print("1. normal_vs_anomaly.png")
print("2. vehicle_count_anomalies.png")
print("3. speed_anomalies.png")
print("4. congestion_distribution.png")