import streamlit as st
import pandas as pd
import joblib
import numpy as np

# load data and model
df = pd.read_csv("Clean_OECD_Municipal_Waste.csv")
model = joblib.load("rf_model.pkl")
scaler = joblib.load("scaler.pkl")
feature_columns = joblib.load("feature_columns.pkl")

st.title("🌍 OECD ♻️ Waste Forecast Dashboard")

# sidebar filters
country = st.sidebar.selectbox("Select Country", sorted(df["Reference area"].unique()))
measure = st.sidebar.selectbox("Select Waste Type", sorted(df["Measure"].unique()))

#year range, based on selected country
available_years = sorted(df[df["Reference area"] == country]["TIME_PERIOD"].unique())
year = st.sidebar.slider("Select Year", min_value=min(available_years), max_value=2027, value=min(available_years))

#Historical data
historical = df[
    (df["Reference area"] == country) &
    (df["Measure"] == measure)
][["TIME_PERIOD", "OBS_VALUE"]].copy()
historical.rename(columns = {"OBS_VALUE": "Waste_Tons"}, inplace = True)
historical["Source"] = "Actual"

#Future prediction
future_years = [y for y in range(2024, 2027)]
future_input_df = pd.DataFrame({
    "Reference area": [country] * len(future_years),
    "Measure": [measure] * len(future_years),
    "OBS_STATUS": ["A"] * len(future_years),
    "TIME_PERIOD": future_years
})

#scale year
scaled_years = scaler.transform(future_input_df[["TIME_PERIOD"]])
future_input_df["Year_Scaled"] = scaled_years

encoded = pd.get_dummies(future_input_df[["Reference area", "Measure", "OBS_STATUS"]], drop_first = True)
for col in feature_columns:
    if col not in encoded.columns and col != "Year_Scaled":
        encoded[col] = 0
encoded = encoded.reindex(columns=[col for col in feature_columns if col != "Year_Scaled"], fill_value=0)

# final input for prediction
X_future = pd.concat([pd.DataFrame(future_input_df["Year_Scaled"]), encoded], axis=1)

#predict
predict_logs = model.predict(X_future)
predicted_tons = np.expm1(predict_logs)

#future data
future_df = pd.DataFrame({
    "TIME_PERIOD": future_years,
    "Waste_Tons": predicted_tons,
    "Source": "Predicted"
})
# cap only if future prediction exceed 120% of last historical value
max_historical = historical["Waste_Tons"].max()
future_df.loc[future_df["Waste_Tons"] > max_historical * 1.2, "Waste_Tons"] = max_historical *1.2
#combined historical and future
combined = pd.concat([historical, future_df])
combined = combined.sort_values("TIME_PERIOD")

# Show selected year

if not historical.empty and year <= historical["TIME_PERIOD"].max():
    selected_row = historical[historical["TIME_PERIOD"] == year]
    if not selected_row.empty:
        value = selected_row["Waste_Tons"].values[0]
        st.metric(f"{measure} in {country} ({year})", f"{value:,.2f} tons (Historical)")
    else:
        st.warning("No historical data available for this selection")
else:
    selected_row = future_df[future_df["TIME_PERIOD"] == year]
    if not selected_row.empty:
        value = selected_row["Waste_Tons"].values[0]
        st.metric(f"{measure} in {country} ({year})", f"{value:,.2f} tons (Predicted)")
    else:
        st.warning("No prediction data available for this selection")

#Line chart to show only up to selected year
#Filtered data and smoothing after filtering
combined_filtered = combined[combined["TIME_PERIOD"] <= year]
combined_filtered["Smoothed"] = combined_filtered["Waste_Tons"].rolling(window=3, min_periods = 1).mean()

st.subheader(f"{measure} Trend in {country} (up to {year})")
if not combined_filtered.empty:
    st.line_chart(combined_filtered.set_index("TIME_PERIOD")["Smoothed"])
else:
    st.warning("No trend data available for this selection.")

#show raw data
with st.expander("show raw data"):
    st.dataframe(combined.reset_index(drop=True))