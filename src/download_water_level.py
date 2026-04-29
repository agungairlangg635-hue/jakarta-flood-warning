import pandas as pd

url = "https://data.jakarta.go.id/apps/download/data/data-tinggi-muka-air-januari-2020.csv"

df = pd.read_csv(url)

print(df.head())

df.to_csv("data/water_level_raw.csv", index=False)
print("Data saved!")