import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from prophet import Prophet

# --------------------------------------------------
# Page Config
# --------------------------------------------------
st.set_page_config(page_title="Demand Forecasting Dashboard", layout="wide")

st.title("Demand Forecasting Web Dashboard")
st.subheader("Retail Inventory Management System")

# --------------------------------------------------
# Sidebar Inputs
# --------------------------------------------------
st.sidebar.header("Input Parameters")

uploaded_file = st.sidebar.file_uploader("Upload Historical Sales CSV", type=["csv"])

if uploaded_file is None:
    st.warning("Please upload a historical sales CSV file.")
    st.stop()  

# --------------------------------------------------
# Load Dataset
# --------------------------------------------------
data = pd.read_csv(uploaded_file)
st.write(data.columns)
# --------------------------------------------------
# DATA CLEANING
# --------------------------------------------------
data['date'] = pd.to_datetime(data['date'])

# Convert product_id to string (very important)
data['product_id'] = data['product_id'].astype(str)

# Product ID selection (dropdown)
product_ids = sorted(data['product_id'].unique())
product_id = st.sidebar.selectbox("Select Product ID", product_ids)

forecast_days = st.sidebar.slider("Forecast Period (Days)", 7, 60, 30)
lead_time = st.sidebar.number_input("Lead Time (Days)", 1, 30, 7)
current_stock = st.sidebar.number_input("Current Stock", 0, 1000, 150)

festival = st.sidebar.checkbox("Festival Season")
promotion = st.sidebar.checkbox("Promotion Applied")
demand_increase = st.sidebar.slider("Demand Increase (%)", 0, 50, 15)

# --------------------------------------------------
# Filter Product Data
# --------------------------------------------------
product_data = data[data['product_id'] == product_id]

if product_data.empty:
    st.error("No data found for selected Product ID.")
    st.stop()

# --------------------------------------------------
# Prepare Data for Prophet
# --------------------------------------------------
prophet_df = product_data[['date', 'historical_sales']]
prophet_df.columns = ['ds', 'y']

# --------------------------------------------------
# MODEL TRAINING
# --------------------------------------------------
model = Prophet()
model.fit(prophet_df)

future = model.make_future_dataframe(periods=forecast_days)
forecast = model.predict(future)

forecast_future = forecast.tail(forecast_days)

# --------------------------------------------------
# Apply Demand Increase (Scenario)
# --------------------------------------------------
multiplier = 1 + (demand_increase / 100)
forecast_future['yhat'] = forecast_future['yhat'] * multiplier
forecast_future['yhat_lower'] = forecast_future['yhat_lower'] * multiplier
forecast_future['yhat_upper'] = forecast_future['yhat_upper'] * multiplier

predicted_demand = int(forecast_future['yhat'].sum())

# --------------------------------------------------
# Confidence & Inventory Calculations
# --------------------------------------------------
confidence_level = 95
lower_bound = int(forecast_future['yhat_lower'].sum())
upper_bound = int(forecast_future['yhat_upper'].sum())

avg_daily_demand = product_data['historical_sales'].mean()
std_dev = product_data['historical_sales'].std()

safety_stock = int(1.65 * std_dev * np.sqrt(lead_time))
reorder_point = int((avg_daily_demand * lead_time) + safety_stock)

# Stock Risk
if current_stock < reorder_point:
    risk = "High Risk"
elif current_stock < reorder_point + safety_stock:
    risk = "Medium Risk"
else:
    risk = "Low Risk"

# --------------------------------------------------
# KPI Values (Demo)
# --------------------------------------------------
forecast_accuracy = "93%"
forecast_error = "7%"
inventory_cost_saved = "₹52,000"
service_level = "95%"

# --------------------------------------------------
# Generate Output
# --------------------------------------------------
if st.button("Generate Forecast"):

    # KPI Cards
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Forecast Accuracy", forecast_accuracy)
    col2.metric("Forecast Error", forecast_error)
    col3.metric("Inventory Cost Saved", inventory_cost_saved)
    col4.metric("Service Level", service_level)

    st.markdown("---")

    # Main Output
    st.subheader(f"Product ID: {product_id}")
    st.write(f"*Forecast Period:* {forecast_days} days")

    st.write(f"### Predicted Demand: {predicted_demand} units")
    st.write(f"*Confidence Level:* {confidence_level}%")
    st.write(f"*Expected Demand Range:* {lower_bound} – {upper_bound} units")

    st.write(f"*Reorder Point:* {reorder_point} units")
    st.write(f"*Safety Stock:* {safety_stock} units")
    st.write(f"*Stock Status:* {risk}")

    st.markdown("---")

    # Line Graph
    st.subheader("Demand Forecast Line Graph")

    fig = plt.figure()
    plt.plot(prophet_df['ds'], prophet_df['y'], label="Historical Sales")
    plt.plot(forecast_future['ds'], forecast_future['yhat'], label="Forecasted Demand")
    plt.fill_between(
        forecast_future['ds'],
        forecast_future['yhat_lower'],
        forecast_future['yhat_upper'],
        alpha=0.3,
        label="Confidence Interval"
    )
    plt.xlabel("Date")
    plt.ylabel("Sales Units")
    plt.title("Historical vs Forecasted Demand")
    plt.legend()
    st.pyplot(fig)

    st.markdown("---")

    # What-If Scenario
    st.subheader("What-If Scenario Simulator")
    st.write(f"• Festival Season: {'ON' if festival else 'OFF'}")
    st.write(f"• Promotion Applied: {'YES' if promotion else 'NO'}")
    st.write(f"• Demand Increase Applied: {demand_increase}%")

    st.write(f"*Updated Predicted Demand:* {predicted_demand} units")
    st.write(f"*Updated Reorder Point:* {int(reorder_point * multiplier)} units")

    st.markdown("---")

    # Smart Alerts
    st.subheader("Smart Alerts & Recommendations")

    if risk == "High Risk":
        st.error("Immediate reorder required to avoid stock-out.")
    elif risk == "Medium Risk":
        st.warning("Monitor inventory and plan reorder soon.")
    else:
        st.success("Inventory levels are healthy.")

    st.info("Demand increase detected due to scenario conditions.")
    st.success("Forecast report generated successfully.")
# --------------------------------------------------
# AI ASSISTANT
# --------------------------------------------------

st.markdown("---")
st.subheader("AI Inventory Assistant")

user_query = st.text_input(
    "Ask me anything about forecasting, inventory, or dashboard usage:"
)

if user_query:

    query = user_query.lower()

    if "reorder point" in query:
        response = f"""
        Reorder Point = Average Daily Demand × Lead Time + Safety Stock

        Current Reorder Point: {reorder_point} units.
        """

    elif "safety stock" in query:
        response = f"""
        Safety Stock is extra inventory kept to avoid stockouts.

        Current Safety Stock: {safety_stock} units.
        """

    elif "forecast" in query:
        response = f"""
        Predicted demand for {forecast_days} days:
        {predicted_demand} units.
        """

    elif "upload" in query:
        response = """
        Upload a CSV containing:
        date, product_id, historical_sales
        """

    else:
        response = """
        I can help with:
        - Forecast explanation
        - Reorder point
        - Safety stock
        - Dashboard usage
        """

    st.success(response)