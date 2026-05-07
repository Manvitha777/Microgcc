#!/usr/bin/env python
# coding: utf-8

# In[2]:


# =========================
# 1. IMPORT LIBRARIES
# =========================

import pandas as pd
import numpy as np

from sklearn.metrics import mean_absolute_error, mean_squared_error
from xgboost import XGBRegressor

from statsmodels.tsa.arima.model import ARIMA
from prophet import Prophet

import matplotlib.pyplot as plt


# In[3]:


df = pd.read_excel("forecasting.xlsx")
df


# In[4]:


df['Date'] = pd.to_datetime(df['Date'], dayfirst=True, errors='coerce')

df = df.sort_values(['State', 'Date'])

df = df.dropna()


# In[5]:


df.isnull().sum()


# In[6]:


df.info()


# In[7]:


df.columns


# In[8]:


df['lag_1'] = df.groupby('State')['Total'].shift(1)
df['lag_7'] = df.groupby('State')['Total'].shift(7)
df['lag_30'] = df.groupby('State')['Total'].shift(30)

df['rolling_mean_7'] = df.groupby('State')['Total'].shift(1).rolling(7).mean()
df['rolling_std_7'] = df.groupby('State')['Total'].shift(1).rolling(7).std()

df['day_of_week'] = df['Date'].dt.dayofweek
df['month'] = df['Date'].dt.month
df['day'] = df['Date'].dt.day

df = df.dropna()


# In[9]:


last_date = df['Date'].max()
test_start = last_date - pd.Timedelta(days=56)

train_df = df[df['Date'] < test_start]
test_df = df[df['Date'] >= test_start]


# In[10]:


features = [
    'lag_1','lag_7','lag_30',
    'rolling_mean_7','rolling_std_7',
    'day_of_week','month','day'
]

X_train = train_df[features]
y_train = train_df['Total']

X_test = test_df[features]
y_test = test_df['Total']

xgb_model = XGBRegressor(
    n_estimators=100,
    learning_rate=0.1,
    max_depth=5
)

xgb_model.fit(X_train, y_train)
xgb_pred = xgb_model.predict(X_test)

results_xgb = pd.DataFrame({
    'State': test_df['State'].values,
    'Date': test_df['Date'].values,
    'Actual': y_test.values,
    'Predicted': xgb_pred
})


# In[11]:


state = "Alabama"

state_df = df[df['State'] == state].copy()
state_df = state_df.sort_values('Date')
state_df = state_df.set_index('Date')


# In[12]:


train = state_df.iloc[:-8]
test = state_df.iloc[-8:]

arima_model = ARIMA(train['Total'], order=(2,1,2))
arima_fit = arima_model.fit()

arima_forecast = arima_fit.forecast(steps=8)

results_arima = pd.DataFrame({
    'Date': test.index,
    'Actual': test['Total'].values,
    'Predicted': arima_forecast.values
})


# In[13]:


prophet_df = state_df[['Total']].reset_index()
prophet_df.columns = ['ds','y']

train_p = prophet_df.iloc[:-8]
test_p = prophet_df.iloc[-8:]

model = Prophet()
model.fit(train_p)

future = model.make_future_dataframe(periods=8)
forecast = model.predict(future)

forecast_8 = forecast[['ds','yhat']].tail(8)

results_prophet = pd.DataFrame({
    'Date': test_p['ds'].values,
    'Actual': test_p['y'].values,
    'Predicted': forecast_8['yhat'].values
})


# In[14]:


def evaluate(actual, predicted):
    mae = mean_absolute_error(actual, predicted)
    rmse = np.sqrt(mean_squared_error(actual, predicted))
    return mae, rmse


# In[15]:


results = []

# ARIMA
mae, rmse = evaluate(results_arima['Actual'], results_arima['Predicted'])
results.append({'Model':'ARIMA','MAE':mae,'RMSE':rmse})

# Prophet
mae, rmse = evaluate(results_prophet['Actual'], results_prophet['Predicted'])
results.append({'Model':'Prophet','MAE':mae,'RMSE':rmse})

# XGBoost (filtered same state)
results_xgb_state = results_xgb[results_xgb['State']==state]

mae, rmse = evaluate(results_xgb_state['Actual'], results_xgb_state['Predicted'])
results.append({'Model':'XGBoost','MAE':mae,'RMSE':rmse})

comparison_df = pd.DataFrame(results).sort_values('RMSE')

print(comparison_df)


# In[16]:


plt.figure(figsize=(10,5))
plt.plot(results_arima['Date'], results_arima['Actual'], label='Actual')
plt.plot(results_arima['Date'], results_arima['Predicted'], label='ARIMA')
plt.legend()
plt.title("ARIMA Forecast")
plt.show()


# In[17]:


comparison_df = comparison_df.sort_values('RMSE')

best_model = comparison_df.iloc[0]['Model']

print("Best Model:", best_model)


# In[19]:


future_predictions = results_xgb.copy()

future_predictions = future_predictions[['State','Date','Predicted']]
future_predictions = future_predictions.sort_values(['State','Date'])

future_predictions.head()


# In[ ]:





# In[ ]:





# In[ ]:




