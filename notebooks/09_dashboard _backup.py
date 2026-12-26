import streamlit as st
import pandas as pd
import joblib
import os


# =====================================================
# PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="Smart City Traffic Analytics",
    page_icon="🚦",
    layout="wide"
)


# =====================================================
# TITLE
# =====================================================

st.title("🚦 Smart City Traffic Analytics")
st.subheader("AI-Based Traffic Congestion Prediction")

st.write(
    "Enter traffic details below and click the Predict button "
    "to get the actual congestion prediction."
)


# =====================================================
# FILE PATHS
# =====================================================

MODEL_PATH = "data/traffic_congestion_model.pkl"
DATA_PATH = "data/cleaned_master_dataset.csv"


# =====================================================
# CHECK MODEL
# =====================================================

if not os.path.exists(MODEL_PATH):

    st.error(
        "Model file not found: data/traffic_congestion_model.pkl"
    )

    st.info(
        "First run 06_ml_model.py to create the trained model."
    )

    st.stop()


# =====================================================
# LOAD MODEL
# =====================================================

try:

    model = joblib.load(MODEL_PATH)

except Exception as e:

    st.error("Unable to load the trained model.")

    st.code(str(e))

    st.stop()


# =====================================================
# LOAD DATASET
# =====================================================

if not os.path.exists(DATA_PATH):

    st.error(
        "Dataset not found: data/cleaned_master_dataset.csv"
    )

    st.stop()


try:

    df = pd.read_csv(DATA_PATH)

except Exception as e:

    st.error("Unable to load dataset.")

    st.code(str(e))

    st.stop()


# =====================================================
# TARGET
# =====================================================

TARGET = "congestion_level"


# =====================================================
# GET MODEL FEATURES
# =====================================================

try:

    model_features = list(model.feature_names_in_)

except Exception:

    model_features = [
        col
        for col in df.columns
        if col not in [
            TARGET,
            "record_id",
            "date_time"
        ]
    ]


# =====================================================
# CHECK FEATURES
# =====================================================

missing_columns = [
    col
    for col in model_features
    if col not in df.columns
]


if missing_columns:

    st.error("Some model columns are missing from the dataset:")

    for col in missing_columns:
        st.write("-", col)

    st.stop()


# =====================================================
# SIDEBAR
# =====================================================

st.sidebar.header("📊 Model Information")

st.sidebar.write(
    "Dataset Records:",
    len(df)
)

st.sidebar.write(
    "Model Features:",
    len(model_features)
)

st.sidebar.write(
    "Target:",
    TARGET
)


# =====================================================
# INPUT SECTION
# =====================================================

st.header("📝 Traffic Input")

st.write(
    "Enter the values used by the machine learning model."
)


input_data = {}


# =====================================================
# CREATE INPUT BOXES
# =====================================================

for column in model_features:

    series = df[column]

    # -------------------------------------------------
    # NUMERIC FEATURE
    # -------------------------------------------------

    if pd.api.types.is_numeric_dtype(series):

        min_value = float(series.min())
        max_value = float(series.max())
        median_value = float(series.median())

        if pd.isna(min_value):
            min_value = 0.0

        if pd.isna(max_value):
            max_value = 100.0

        if pd.isna(median_value):
            median_value = min_value

        # Prevent invalid slider range
        if min_value == max_value:

            input_data[column] = st.number_input(
                column,
                value=median_value
            )

        else:

            input_data[column] = st.number_input(
                column,
                min_value=min_value,
                max_value=max_value,
                value=median_value
            )


    # -------------------------------------------------
    # CATEGORICAL FEATURE
    # -------------------------------------------------

    else:

        options = (
            series
            .dropna()
            .astype(str)
            .unique()
            .tolist()
        )

        options = sorted(options)

        if len(options) == 0:

            input_data[column] = st.text_input(
                column,
                value=""
            )

        else:

            input_data[column] = st.selectbox(
                column,
                options
            )


# =====================================================
# SHOW INPUT DATA
# =====================================================

with st.expander("🔎 View Input Data"):

    input_preview = pd.DataFrame(
        [input_data]
    )

    st.dataframe(
        input_preview,
        use_container_width=True
    )


# =====================================================
# PREDICTION BUTTON
# =====================================================

st.divider()

predict_button = st.button(
    "🚦 Predict Traffic Congestion",
    type="primary",
    use_container_width=True
)


# =====================================================
# PREDICTION
# =====================================================

if predict_button:

    try:

        # Create DataFrame
        input_df = pd.DataFrame(
            [input_data]
        )

        # Make sure column order is EXACTLY same as training
        input_df = input_df[
            model_features
        ]

        # ---------------------------------------------
        # PREDICTION
        # ---------------------------------------------

        prediction = model.predict(
            input_df
        )

        predicted_level = prediction[0]


        # ---------------------------------------------
        # DISPLAY RESULT
        # ---------------------------------------------

        st.success(
            "Prediction completed successfully!"
        )

        st.header("🎯 Prediction Result")

        col1, col2 = st.columns(2)

        with col1:

            st.metric(
                "Traffic Congestion Level",
                str(predicted_level)
            )


        # ---------------------------------------------
        # CONFIDENCE
        # ---------------------------------------------

        with col2:

            if hasattr(model, "predict_proba"):

                probabilities = model.predict_proba(
                    input_df
                )

                confidence = (
                    probabilities.max() * 100
                )

                st.metric(
                    "Prediction Confidence",
                    f"{confidence:.2f}%"
                )

            else:

                st.metric(
                    "Prediction Confidence",
                    "N/A"
                )


        # ---------------------------------------------
        # PROBABILITY TABLE
        # ---------------------------------------------

        if hasattr(model, "predict_proba"):

            probabilities = model.predict_proba(
                input_df
            )[0]

            try:

                classes = model.classes_

            except Exception:

                classes = []

            if len(classes) == len(probabilities):

                probability_df = pd.DataFrame(
                    {
                        "Congestion Level": classes,
                        "Probability (%)": [
                            round(
                                p * 100,
                                2
                            )
                            for p in probabilities
                        ]
                    }
                )

                st.subheader(
                    "📈 Prediction Probability"
                )

                st.dataframe(
                    probability_df,
                    use_container_width=True
                )


        # ---------------------------------------------
        # INTERPRETATION
        # ---------------------------------------------

        st.subheader(
            "💡 Prediction Interpretation"
        )

        level = str(
            predicted_level
        ).lower()

        if "high" in level:

            st.error(
                "⚠️ High traffic congestion detected. "
                "Traffic management action may be required."
            )

        elif "medium" in level:

            st.warning(
                "⚠️ Medium traffic congestion detected. "
                "Traffic conditions should be monitored."
            )

        elif "low" in level:

            st.success(
                "✅ Low traffic congestion detected. "
                "Traffic flow is relatively normal."
            )

        else:

            st.info(
                f"Predicted congestion level: "
                f"{predicted_level}"
            )


    except Exception as e:

        st.error(
            "Prediction failed."
        )

        st.code(
            str(e)
        )


# =====================================================
# FOOTER
# =====================================================

st.divider()

st.caption(
    "Smart City Traffic Analytics | "
    "Machine Learning Based Traffic Congestion Prediction"
)