import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
import pickle

# =========================
# 1. LOAD DATA
# =========================
df = pd.read_csv("dkpp-od_34310_tingkat_konsumsi_garam_berdasarkan_kabupatenkota_v1_data.csv")

# rapihin kolom
df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")

# =========================
# 2. BERSIHKAN DATA
# =========================
df['nama_kabupaten_kota'] = df['nama_kabupaten_kota'].str.strip()

# filter kabupaten bandung (anti error)
df_filter = df[
    (df['nama_kabupaten_kota'].str.contains('BANDUNG', case=False)) &
    (df['nama_kabupaten_kota'].str.contains('KABUPATEN'))
]

if df_filter.empty:
    print("❌ Data kosong!")
    exit()

# =========================
# 3. GROUP DATA
# =========================
df_clean = df_filter.groupby('tahun')['total'].mean().reset_index()

print("Data dipakai:")
print(df_clean)

# =========================
# 4. X DAN Y
# =========================
X = df_clean[['tahun']]
Y = df_clean['total']

# =========================
# 5. MODEL
# =========================
model = LinearRegression()
model.fit(X, Y)

Y_pred = model.predict(X)

# =========================
# 6. GRAFIK
# =========================
plt.figure()

plt.scatter(df_clean['tahun'], df_clean['total'], label='Data Asli')
plt.plot(df_clean['tahun'], Y_pred, label='Regresi')

plt.xlabel("Tahun")
plt.ylabel("Konsumsi Garam")
plt.title("Regresi Konsumsi Garam Kabupaten Bandung")
plt.legend()

# tampilkan
plt.show()

# simpan gambar
plt.savefig("grafik_garam.png")

# =========================
# 7. SIMPAN MODEL
# =========================
with open("model_garam.pkl", "wb") as f:
    pickle.dump(model, f)

print("✅ Model + grafik berhasil dibuat!")