from flask import Flask, render_template, request
import pickle
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import os

app = Flask(__name__)

# =========================
# PASTIKAN FOLDER STATIC ADA
# =========================
if not os.path.exists("static"):
    os.makedirs("static")

# =========================
# LOAD MODEL
# =========================
model = pickle.load(open("model_garam.pkl", "rb"))

# =========================
# LOAD DATA
# =========================
df = pd.read_csv("dkpp-od_34310_tingkat_konsumsi_garam_berdasarkan_kabupatenkota_v1_data.csv")
df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")

df_clean = df[['tahun','total']]

# =========================
# ROUTE HOME
# =========================
@app.route("/")
def home():
    return render_template("index.html")

# =========================
# ROUTE PREDICT
# =========================
@app.route("/predict", methods=["POST"])
def predict():
    tahun = int(request.form["tahun"])

    # prediksi
    hasil = model.predict(np.array([[tahun]]))[0]

    # =========================
    # BUAT GRAFIK
    # =========================
    X = df_clean[['tahun']]
    Y = df_clean['total']
    Y_pred = model.predict(X)

    plt.figure()

    # data asli
    plt.scatter(X, Y, label='Data')

    # garis regresi
    plt.plot(X, Y_pred, label='Regresi')

    # titik prediksi user
    plt.scatter(tahun, hasil, label='Prediksi')

    plt.legend()
    plt.xlabel("Tahun")
    plt.ylabel("Konsumsi Garam")
    plt.title("Grafik Prediksi Konsumsi Garam")

    # simpan grafik
    plt.savefig("static/grafik_garam.png")
    plt.close()

    return render_template("index.html", tahun=tahun, hasil=round(hasil, 2))

# =========================
# RUN APP (LOKAL + RAILWAY)
# =========================
if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=True)