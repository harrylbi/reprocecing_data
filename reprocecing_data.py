import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
import sys

def preprocess_data(input_csv, output_csv):
    # 1️ Baca dataset
    df = pd.read_csv(input_csv)
    print("✅ Dataset berhasil dibaca:", df.shape)

    # 2️ Konversi kolom 'Semester' ke numerik
    df['Semester'] = pd.to_numeric(df['Semester'], errors='coerce')
    df = df.dropna(subset=['Semester'])
    print("Nilai unik Semester:", df['Semester'].unique())

    # 3️ Batasi Semester agar 1–8 saja
    df = df[(df['Semester'] >= 1) & (df['Semester'] <= 8)]

    # 4️ Deteksi dan hapus outlier dengan IQR
    exclude_cols = ['ID', 'Nomor HP']
    num_cols = [col for col in df.select_dtypes(include=[np.number]).columns if col not in exclude_cols]

    Q1 = df[num_cols].quantile(0.25)
    Q3 = df[num_cols].quantile(0.75)
    IQR = Q3 - Q1
    df_no_outliers = df[~((df[num_cols] < (Q1 - 1.5 * IQR)) |
                          (df[num_cols] > (Q3 + 1.5 * IQR))).any(axis=1)]

    print(f"Data sebelum hapus outlier: {df.shape[0]}, sesudah: {df_no_outliers.shape[0]}")

    # 5️ Normalisasi kolom numerik (kecuali Semester)
    scaler = StandardScaler()
    scaled_cols = [col for col in num_cols if col not in ['Semester']]
    if len(scaled_cols) > 0:
        df_no_outliers[scaled_cols] = scaler.fit_transform(df_no_outliers[scaled_cols])
        print("✅ Normalisasi selesai untuk kolom:", scaled_cols)
    else:
        print("⚠️ Tidak ada kolom numerik lain untuk dinormalisasi")

    # 6️ Encode kolom kategorikal
    encoder = LabelEncoder()
    cat_cols = df_no_outliers.select_dtypes(exclude=[np.number]).columns.tolist()
    print("Kolom kategorikal yang akan di-encode:", cat_cols)

    for col in cat_cols:
        df_no_outliers[col] = encoder.fit_transform(df_no_outliers[col].astype(str))

    # 7️ Simpan hasil akhir
    df_no_outliers.to_csv(output_csv, index=False)
    print(f"✅ File hasil preprocessing disimpan sebagai: {output_csv}")

# ---------------- MAIN ----------------
if __name__ == "__main__":
    if len(sys.argv) >= 3:
        input_csv = sys.argv[1]
        output_csv = sys.argv[2]
    else:
        input_csv = "recruitment_All_2025_10_06_151444.csv"
        output_csv = "processed_dataset.csv"

    preprocess_data(input_csv, output_csv)
