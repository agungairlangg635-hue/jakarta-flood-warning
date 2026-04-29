import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("data/flood_ml_dataset.csv")
df["tanggal"] = pd.to_datetime(df["tanggal"])

# 1. Trend rata-rata tinggi air
daily = df.groupby("tanggal")["tinggi_air"].mean()

plt.figure(figsize=(12, 5))
daily.plot()
plt.title("Average Daily Water Level in Jakarta")
plt.xlabel("Date")
plt.ylabel("Water Level")
plt.tight_layout()
plt.savefig("reports/figures/water_level_trend.png")
plt.close()

# 2. Distribusi label banjir
label_counts = df["banjir_hplus1"].value_counts().sort_index()

plt.figure(figsize=(6, 4))
label_counts.plot(kind="bar")
plt.title("Flood Label Distribution")
plt.xlabel("Flood H+1 Label")
plt.ylabel("Count")
plt.tight_layout()
plt.savefig("reports/figures/label_distribution.png")
plt.close()

# 3. Feature importance
fi = pd.read_csv("reports/feature_importance.csv")

plt.figure(figsize=(8, 5))
plt.barh(fi["feature"], fi["importance"])
plt.title("Feature Importance")
plt.xlabel("Importance")
plt.tight_layout()
plt.savefig("reports/figures/feature_importance.png")
plt.close()

print("Visualizations saved to reports/figures/")