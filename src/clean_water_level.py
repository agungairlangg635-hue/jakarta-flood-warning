import pandas as pd

df = pd.read_csv("data/water_level_raw.csv")

print("=== Kolom asli ===")
print(df.columns.tolist())

df.columns = (
    df.columns
    .str.lower()
    .str.strip()
    .str.replace(" ", "_")
    .str.replace("/", "_")
)

print("\n=== Preview data ===")
print(df.head())

print("\n=== Info data ===")
print(df.info())

df.to_csv("data/water_level_clean.csv", index=False)
print("\nData saved to data/water_level_clean.csv")