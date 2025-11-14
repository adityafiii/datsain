import pandas as pd
import os

def normalisasi_data():
    # === Lokasi file input/output ===
    input_path = os.path.join("data", "data.xlsx")
    output_dir = "normalisasi"
    output_path = os.path.join(output_dir, "data_normalisasi.xlsx")

    # Pastikan folder ada
    if not os.path.exists(input_path):
        raise FileNotFoundError(f"File data.xlsx pada folder data tidak ditemukan di: {input_path}")

    # Membaca file Excel
    df = pd.read_excel(input_path)

    # Pastikan kolom sesuai
    required_cols = ["NIM", "Ips (2021-1)", "Ips (2022-2)"]
    if not all(col in df.columns for col in required_cols):
        raise ValueError(f"File Excel harus memiliki kolom: {required_cols}")

    # === Proses Normalisasi ===
    def hitung_label(row):
        ips1 = float(row["Ips (2021-1)"])
        ips2 = float(row["Ips (2022-2)"])
        rata = (ips1 + ips2) / 2

        if ips2 > ips1:
            status = "naik"
        elif ips2 < ips1:
            status = "turun"
        else:
            status = "stabil"

        # Label kecocokan
        if rata >= 3 and status == "naik":
            label = "sangat cocok"
        elif rata >= 3 and status in ["stabil", "turun"]:
            label = "cocok"
        elif 2 <= rata < 3 and status == "naik":
            label = "meragukan"
        elif 2 <= rata < 3 and status == "stabil":
            label = "tidak cocok"
        else:
            label = "sangat tidak cocok"

        return pd.Series([rata, status, label])

    # Hitung kolom tambahan
    df[["rata_rata", "status", "label_kecocokan"]] = df.apply(hitung_label, axis=1)

    # Simpan hasil ke folder normalisasi
    os.makedirs(output_dir, exist_ok=True)
    df.to_excel(output_path, index=False)

    print(f"Data normalisasi berhasil disimpan di: {output_path}")
    return output_path


if __name__ == "__main__":
    normalisasi_data()
