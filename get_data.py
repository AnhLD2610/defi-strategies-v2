import pandas as pd
import requests
import altair as alt

url = 'https://api-v2.pendle.finance/core/v1/1/markets/0xC5ECdAfBEDe3c8436C9C09E60bFFaC3731A9B28E/historical-data?time_frame=hour&timestamp_start=2025-05-12%2000%3A00%3A00&timestamp_end=2025-07-30%2000%3A00%3A00'
# url = 'https://api-v2.pendle.finance/core/v1/1/markets/0x71d4a6bac0fe7210309b6a3807cf2bad13d7c1e1/historical-data?time_frame=hour&timestamp_start=2025-07-20%2000%3A00%3A00&timestamp_end=2025-07-30%2000%3A00%3A00'
# url = 'https://api-v2.pendle.finance/core/v1/1/markets/0x51026ab8b54767e67f7f5543c86bf718cf00cb4c/historical-data?time_frame=hour&timestamp_start=2025-05-10+11%3A00%3A00&timestamp_end=2025-07-30+21%3A00%3A00'
# url = 'https://api-v2.pendle.finance/core/v1/999/markets/0x905a911e627eccc7a0ee3a30bb4f7e98501a1fb1/historical-data?time_frame=hour&timestamp_start=2025-05-10+11%3A00%3A00&timestamp_end=2025-07-30+21%3A00%3A00'
headers = {'accept': 'application/json'}
response = requests.get(url, headers=headers)
data = response.json()

# Convert the timestamp to datetime objects
data['timestamp'] = pd.to_datetime(data['timestamp'], unit='s')

# Create a DataFrame
df = pd.DataFrame(data)

# Convert numeric columns to appropriate types
numeric_cols = ['maxApy', 'baseApy', 'underlyingApy', 'impliedApy', 'tvl']
for col in numeric_cols:
  df[col] = pd.to_numeric(df[col])

# df.head()
print(df)

df['timestamp'] = pd.to_datetime(df['timestamp'])

df['date'] = df['timestamp'].dt.floor('D')

df_daily = df.groupby('date', as_index=False).mean(numeric_only=True)

print(df_daily)
print(f"Số ngày: {len(df_daily)}")
df_daily = df.groupby(df.index // 24).mean(numeric_only=True)

df['timestamp'] = pd.to_datetime(df['timestamp'])

df['date'] = df['timestamp'].dt.floor('D')

df_daily = df.groupby('date', as_index=False).mean(numeric_only=True)

df_daily['groundtruth'] = df_daily['underlyingApy'].shift(-1)

df_daily = df_daily.dropna(subset=['groundtruth']).reset_index(drop=True)

print(df_daily)

df_daily.to_csv("output.csv", index=False)
