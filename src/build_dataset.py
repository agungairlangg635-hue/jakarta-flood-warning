import pandas as pd

df = pd.read_csv("data/water_level_clean.csv")

# Bersihkan nama kolom
df.columns = (
    df.columns
    .str.lower()
    .str.strip()
    .str.replace(" ", "_")
)

# Ambil kolom penting
df = df[["nama_pintu_air", "tanggal", "tinggi_air", "status_siaga"]]

# Bersihkan status
df["status_siaga"] = (
    df["status_siaga"]
    .astype(str)
    .str.replace("Status :", "", regex=False)
    .str.strip()
)

# Ubah tinggi air ke angka
df["tinggi_air"] = pd.to_numeric(df["tinggi_air"], errors="coerce")

# Ubah tanggal
df["tanggal"] = pd.to_datetime(df["tanggal"], errors="coerce")

# Buang data kosong
df = df.dropna(subset=["tanggal", "tinggi_air"])

# Label banjir sederhana
# Normal = 0, selain Normal = 1
df["banjir_label"] = (df["status_siaga"].str.lower() != "normal").astype(int)
# Urutkan berdasarkan lokasi & waktu
df = df.sort_values(["nama_pintu_air", "tanggal"])

# Buat label H+1 (besok)
df["banjir_hplus1"] = df.groupby("nama_pintu_air")["banjir_label"].shift(-1)

# Buang baris terakhir tiap group (yang tidak punya label besok)
df = df.dropna(subset=["banjir_hplus1"])

# Ubah ke integer
df["banjir_hplus1"] = df["banjir_hplus1"].astype(int)
# Feature tanggal
df["day"] = df["tanggal"].dt.day
df["month"] = df["tanggal"].dt.month
df["dayofweek"] = df["tanggal"].dt.dayofweek

print(df.head())
print("\nDistribusi label:")
print(df["banjir_label"].value_counts())

df.to_csv("data/flood_ml_dataset.csv", index=False)
print("\nDataset ML saved to data/flood_ml_dataset.csv")

# Lag features (H-1, H-2, H-3)
df["lag1"] = df.groupby("nama_pintu_air")["tinggi_air"].shift(1)
df["lag2"] = df.groupby("nama_pintu_air")["tinggi_air"].shift(2)
df["lag3"] = df.groupby("nama_pintu_air")["tinggi_air"].shift(3)

# Rolling mean
df["mean_3"] = df.groupby("nama_pintu_air")["tinggi_air"].rolling(3).mean().reset_index(0, drop=True)

# Drop NA
df = df.dropna()

df.to_csv("data/flood_ml_dataset.csv", index=False)