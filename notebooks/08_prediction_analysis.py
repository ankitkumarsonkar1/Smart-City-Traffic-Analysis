# ==========================================
# STEP 8 - PREDICTION RESULT ANALYSIS
# ==========================================

import pandas as pd
import matplotlib.pyplot as plt


# ==========================================
# 1. LOAD PREDICTION RESULTS
# ==========================================

DATA_PATH = "data/prediction_result.csv"

df = pd.read_csv(DATA_PATH)

print("\n===== PREDICTION RESULTS LOADED =====")

print("Rows:", len(df))
print("Columns:", len(df.columns))

print("\nPrediction Data:")
print(df)


# ==========================================
# 2. CHECK PREDICTION COLUMN
# ==========================================

prediction_column = "predicted_congestion_level"

if prediction_column not in df.columns:

    print("\nERROR:")
    print("Prediction column nahi mili.")

    print("\nAvailable columns:")
    print(df.columns.tolist())

    raise SystemExit


# ==========================================
# 3. PREDICTION SUMMARY
# ==========================================

print("\n===== PREDICTION SUMMARY =====")

prediction_counts = df[
    prediction_column
].value_counts()

print(prediction_counts)


# ==========================================
# 4. DISPLAY MOST COMMON CONGESTION LEVEL
# ==========================================

most_common = prediction_counts.idxmax()

print("\nMost Predicted Congestion Level:")
print(most_common)


# ==========================================
# 5. CONFIDENCE ANALYSIS
# ==========================================

confidence_column = "prediction_confidence"

if confidence_column in df.columns:

    average_confidence = df[
        confidence_column
    ].mean()

    print("\nAverage Prediction Confidence:")
    print(
        round(average_confidence, 2),
        "%"
    )


# ==========================================
# 6. TRAFFIC INPUT SUMMARY
# ==========================================

print("\n===== TRAFFIC INPUT SUMMARY =====")

for column in [
    "vehicle_count",
    "average_speed_kmph",
    "heavy_vehicle_pct",
    "hour"
]:

    if column in df.columns:

        print(
            column,
            ":",
            df[column].iloc[0]
        )


# ==========================================
# 7. CONGESTION DISTRIBUTION GRAPH
# ==========================================

plt.figure(figsize=(8, 5))

prediction_counts.plot(
    kind="bar"
)

plt.title(
    "Predicted Traffic Congestion Levels"
)

plt.xlabel(
    "Congestion Level"
)

plt.ylabel(
    "Number of Predictions"
)

plt.xticks(
    rotation=0
)

plt.tight_layout()

plt.show()


# ==========================================
# 8. CONFIDENCE GRAPH
# ==========================================

if confidence_column in df.columns:

    plt.figure(figsize=(8, 5))

    plt.bar(
        range(len(df)),
        df[confidence_column]
    )

    plt.title(
        "Prediction Confidence"
    )

    plt.xlabel(
        "Prediction"
    )

    plt.ylabel(
        "Confidence (%)"
    )

    plt.tight_layout()

    plt.show()


# ==========================================
# 9. SAVE ANALYSIS SUMMARY
# ==========================================

summary = {
    "total_predictions": len(df),
    "most_common_congestion": most_common
}

if confidence_column in df.columns:

    summary[
        "average_confidence"
    ] = round(
        df[confidence_column].mean(),
        2
    )


summary_df = pd.DataFrame(
    [summary]
)

summary_df.to_csv(
    "data/prediction_analysis_summary.csv",
    index=False
)


# ==========================================
# 10. COMPLETION MESSAGE
# ==========================================

print("\n================================")
print("STEP 8 COMPLETED!")
print("================================")

print(
    "Saved file:"
)

print(
    "data/prediction_analysis_summary.csv"
)