import streamlit as st
import pandas as pd
import pickle
import matplotlib.pyplot as plt

# Load data
data = pd.read_csv("crop_price.csv")
data['Date'] = pd.to_datetime(data['Date'])
data['Year'] = data['Date'].dt.year
data['Month'] = data['Date'].dt.month

# Load model
with open("model.pkl", "rb") as f:
    model = pickle.load(f)

st.set_page_config(page_title="Crop Advisory System", layout="wide")

st.title("🌾 Smart Crop Price Prediction & Advisory System")

# Sidebar
st.sidebar.header("Input Parameters")

crop_list = data['Crop'].unique().tolist()
crop = st.sidebar.selectbox("Select Crop", crop_list)

year = st.sidebar.number_input("Select Year", 2022, 2030, 2024)
month = st.sidebar.slider("Select Month", 1, 12)

yield_amount = st.sidebar.number_input("Expected Yield (Quintals)", 1, 500, 50)
cost = st.sidebar.number_input("Estimated Total Cost (₹)", 1000, 1000000, 50000)

# Encode crop
crop_code = crop_list.index(crop)

input_df = pd.DataFrame([[year, month, crop_code]],
                        columns=['Year', 'Month', 'Crop_Code'])

if st.sidebar.button("Predict"):

    predicted_price = model.predict(input_df)[0]

    st.subheader(f"📊 Predicted Price: ₹ {round(predicted_price, 2)}")

    # Advisory logic
    latest_price = data[data['Crop'] == crop]['Price'].iloc[-1]

    if predicted_price > latest_price:
        st.success("📈 Recommendation: Wait before selling. Price likely to increase.")
    else:
        st.warning("📉 Recommendation: Sell now before potential drop.")

    # Profit Estimation
    expected_revenue = predicted_price * yield_amount
    profit = expected_revenue - cost

    st.subheader("💰 Profit Estimation")
    st.write(f"Expected Revenue: ₹ {round(expected_revenue,2)}")
    st.write(f"Estimated Profit: ₹ {round(profit,2)}")

# Historical Trend
st.subheader("📈 Historical Price Trend")

crop_data = data[data['Crop'] == crop]

fig, ax = plt.subplots()
ax.plot(crop_data['Date'], crop_data['Price'])
ax.set_xlabel("Date")
ax.set_ylabel("Price")
ax.set_title(f"{crop} Price Trend")

st.pyplot(fig)