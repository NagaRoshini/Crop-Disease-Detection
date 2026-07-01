import pandas as pd

df = pd.read_csv("crop_disease_weather.csv")
print("✅ Columns in your dataset:\n", df.columns.tolist())
print("\n🪶 First few rows:\n", df.head())
