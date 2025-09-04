import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.arima.model import ARIMA

# Load dataset
df = pd.read_csv("synthetic_sales_data.csv")

# Fix date format (your dataset uses DD-MM-YY)
df["Date"] = pd.to_datetime(df["Date"], format="%d-%m-%y")


# Set index & frequency
df = df.set_index("Date")
df = df.asfreq("D")

# Plot sales
plt.figure(figsize=(12,6))
plt.plot(df.index, df["Sales"], label="Sales")
plt.title("Sales Trend Over Time")
plt.xlabel("Date")
plt.ylabel("Sales")
plt.legend()
plt.show()

# ARIMA model
model = ARIMA(df["Sales"], order=(1,1,1))
model_fit = model.fit()
print(model_fit.summary())

# Forecast
forecast = model_fit.get_forecast(steps=30)
forecast_df = forecast.summary_frame()

# Plot forecast
plt.figure(figsize=(12,6))
plt.plot(df.index, df["Sales"], label="Historical")
plt.plot(forecast_df.index, forecast_df["mean"], label="Forecast", color="red")
plt.fill_between(forecast_df.index,
                 forecast_df["mean_ci_lower"],
                 forecast_df["mean_ci_upper"],
                 color="pink", alpha=0.3)
plt.title("Sales Forecast (Next 30 Days)")
plt.xlabel("Date")
plt.ylabel("Sales")
plt.legend()
plt.show()

# Forecasted values
print("\nForecasted Sales (Next 30 Days):")
print(forecast_df[["mean"]])
