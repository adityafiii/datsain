import os
import tkinter as tk
import pandas as pd
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import LabelEncoder
import joblib
from sklearn.metrics import accuracy_score

MODEL_KNN_PATH = "model/knn_model.pkl"
MODEL_NB_PATH = "model/naive_bayes_model.joblib"
ENCODER_PATH = "model/label_encoder.pkl"
accuracyKNN_PATH = "model/accuracyKNN.txt"
accuracyNB_PATH = "model/accuracyNB.txt"

# === 1. model ===

# mengecek adanya model
def load_or_train_model():
    if os.path.exists(MODEL_KNN_PATH) and os.path.exists(ENCODER_PATH) and os.path.exists(MODEL_NB_PATH):
        print(" Memuat model yang sudah disimpan...")
        knn = joblib.load(MODEL_KNN_PATH)
        nb = joblib.load(MODEL_NB_PATH)
        le = joblib.load(ENCODER_PATH)
        if os.path.exists(accuracyKNN_PATH):
            with open(accuracyKNN_PATH) as f:
                accuracyKNN = float(f.read())
        else:
                accuracyKNN = None
        if os.path.exists(accuracyNB_PATH):
            with open(accuracyNB_PATH) as f:
                accuracyNB = float(f.read())
        else:
                accuracyNB = None
        print(" Model berhasil dimuat.")
        return knn, nb, le, accuracyKNN, accuracyNB
    else:
        print(" Model belum ada, menjalankan training baru...")

        # membaca exel data training
        hasil_normalisasi_path = os.path.join("training", "data_training.xlsx")
        train_df = pd.read_excel(hasil_normalisasi_path)

        X_train = train_df[["Ips (2021-1)", "Ips (2022-2)", "rata_rata"]].values
        y_train = train_df["label_kecocokan"].values

        # memasukkan label
        le = LabelEncoder()
        y_train_encoded = le.fit_transform(y_train)

        # melatih model K-NN
        knn = KNeighborsClassifier(n_neighbors=3)
        knn.fit(X_train, y_train_encoded)

        # Hitung akurasi model K-NN
        y_pred = knn.predict(X_train)
        accuracyKNN = accuracy_score(y_train_encoded, y_pred)

        # Model Naive Bayes
        nb = GaussianNB()
        nb.fit(X_train, y_train_encoded)

        # Hitung akurasi model Naive Bayes
        y_pred_nb = nb.predict(X_train)
        accuracyNB = accuracy_score(y_train_encoded, y_pred_nb)

        # Simpan model,encoder, dan akurasi
        os.makedirs("model", exist_ok=True)
        joblib.dump(knn, MODEL_KNN_PATH)
        joblib.dump(nb,MODEL_NB_PATH)
        joblib.dump(le, ENCODER_PATH)
        with open(accuracyKNN_PATH, "w") as f:
            f.write(f"{accuracyKNN}")
        with open(accuracyNB_PATH, "w") as f:
            f.write(f"{accuracyNB}")
        print(f" Akurasi model K-NN pada data training: {accuracyKNN * 100:.2f}%")
        print(f" Akurasi model NB pada data training: {accuracyNB * 100:.2f}%")
        print("Model berhasil dilatih dan disimpan.")
        return knn, nb, le, accuracyKNN, accuracyNB

# === 2. Muat atau latih model ===
knn, nb, le , accuracyKNN, accuracyNB = load_or_train_model()

# === 3. GUI ===
root = tk.Tk()
root.title("K-NN Penilaian Kecocokan Penerima KIP")
root.geometry("640x640")
root.resizable(False, False)

def validate_input(value_if_allowed):
    if value_if_allowed == "":
        return True  # boleh kosong dulu
    try:
        val = float(value_if_allowed)
        return 0 <= val <= 4.0
    except ValueError:
        return False
    
tk.Label(root, text="Prediksi Kecocokan Penerima KIP", font=("Arial", 14, "bold")).pack(pady=10)

entries = {}
for field in ["IPS Ganjil", "IPS Genap"]:
    frame = tk.Frame(root)
    frame.pack(pady=5)
    tk.Label(frame, text=field, width=15, anchor="w").pack(side="left", padx=5)
    vcmd = (root.register(validate_input), "%P")
    ent = tk.Entry(frame, validate="key", validatecommand=vcmd, width=10)
    ent.pack(side="right", padx=5)
    entries[field] = ent

# Label untuk menampilkan hasil prediksi
hasil_label = tk.Label(root, text="Belum ada hasil prediksi", fg="gray", font=("Arial", 11),justify="left")
hasil_label.pack(pady=1)
hasil_KNN = tk.Label(root, text="", fg="gray", font=("Arial", 11),justify="left")
hasil_KNN.pack(pady=0.8)
hasil_NB = tk.Label(root, text="", fg="gray", font=("Arial", 11),justify="left")
hasil_NB.pack(pady=0.8)
def prediksi_manual():
    try:
        ips1 = float(entries["IPS Ganjil"].get())
        ips2 = float(entries["IPS Genap"].get())
        rata = (ips1 + ips2) / 2
        if ips2 > ips1:
            status = "naik"
        elif ips2 < ips1:
            status = "turun"
        else:
            status = "stabil"
        data = [[ips1, ips2, rata]]
        predKKN = knn.predict(data)[0]
        probasKKN = knn.predict_proba(data)[0]
        KNNConfidence = probasKKN.max() * 100
        predNB = nb.predict(data)[0]
        probasNB = nb.predict_proba(data)[0]
        NBConfidence = probasNB.max() * 100
        KKN = le.inverse_transform([predKKN])[0]
        NB = le.inverse_transform([predNB])[0]

        hasil_label.config(
            text=f"""
IPS Ganjil  : {ips1}
IPS Genap   : {ips2}
Status Nilai: {status}
""",
            fg="black"
        )
        hasil_KNN.config(text=f"""
K-Nearest Neighbor:
Prediksi          : {KKN.upper()}
Tingkat Keyakinan : {KNNConfidence:.2f}%
                 """,fg="black",justify="left")
        hasil_NB.config(text=f"""
Naive-Bayes:
Prediksi          : {NB.upper()}
Tingkat Keyakinan : {NBConfidence:.2f}%
                 """,fg="black",justify="left")
    except ValueError:
        hasil_label.config(text=" Masukkan nilai IPS yang valid!", fg="red")


tk.Button(root, text="Prediksi", command=prediksi_manual, bg="lightblue", font=("Arial", 11, "bold")).pack(pady=15)

# Tampilkan akurasi
if accuracyKNN is not None:
    tk.Label(root, text=f"Akurasi model K-NN: {accuracyKNN * 100:.2f}%", fg="green", font=("Arial", 10, "bold")).pack(pady=5)
else:
    tk.Label(root, text=f"Model dimuat dari file (tanpa training ulang)", fg="gray").pack(pady=5)
if accuracyNB is not None:
    tk.Label(root, text=f"Akurasi model Naive Bayes: {accuracyNB * 100:.2f}%", fg="green", font=("Arial", 10, "bold")).pack(pady=5)
else:
    tk.Label(root, text=f"Model dimuat dari file (tanpa training ulang)", fg="gray").pack(pady=5)

tk.Label(root, text="Masukkan nilai IPS lalu klik Prediksi", fg="gray").pack()

root.mainloop()
