import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.arima.model import ARIMA
from sklearn.metrics import mean_absolute_error, mean_squared_error
import numpy as np

# Load dataset
df = pd.read_csv('your_stock_data.csv')

# Check first few dates to confirm format
print(df['Date'].head())

# Parse Date (adjust format as needed)
df['Date'] = pd.to_datetime(df['Date'], format='%d-%m-%y')  # or '%m-%d-%y' if applicable

# Set index and frequency
df = df.set_index('Date')
df = df.asfreq('D')
df = df.ffill()

# EDA
plt.figure(figsize=(10,6))
plt.plot(df['Close'])
plt.title('Stock Close Price Over Time')
plt.xlabel('Date')
plt.ylabel('Close Price')
plt.grid()
plt.show()

# Feature Engineering
df['Lag1'] = df['Close'].shift(1)
df['MA5'] = df['Close'].rolling(window=5).mean()
df = df.dropna()

# Model Training
train = df.iloc[:-30]
test = df.iloc[-30:]

model = ARIMA(train['Close'], order=(5,1,0))
model_fit = model.fit()

# Forecast
forecast = model_fit.forecast(steps=30)
forecast = forecast.set_axis(test.index)

# Evaluation
mae = mean_absolute_error(test['Close'], forecast)
rmse = np.sqrt(mean_squared_error(test['Close'], forecast))
mape = np.mean(np.abs((test['Close'] - forecast) / test['Close'])) * 100

print(f'MAE: {mae}')
print(f'RMSE: {rmse}')
print(f'MAPE: {mape}%')

# Plot
plt.figure(figsize=(10,6))
plt.plot(train.index, train['Close'], label='Training Data')
plt.plot(test.index, test['Close'], label='Actual Prices')
plt.plot(forecast.index, forecast, label='Forecasted Prices', color='red')
plt.title('ARIMA Forecast vs Actual')
plt.xlabel('Date')
plt.ylabel('Close Price')
plt.legend()
plt.grid()
plt.show()
