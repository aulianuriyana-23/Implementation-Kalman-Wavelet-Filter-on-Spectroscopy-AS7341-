from pathlib import Path
import numpy as np
import pandas as pd

# Import modul lokal
from a_kalibrasi import load_dan_bersihkan_data, kalibrasi_reflektansi, KANAL_COLS
from b_hybrid_filter import proses_hybrid_filter

def main():
    base_dir = Path(__file__).resolve().parent
    file_csv = base_dir / 'Hasil_Data_Pengukuran_Phantom_Variasi.csv'
    
    if not file_csv.exists():
        print("!File data mentah tidak ditemukan!")
        return

    print("Memproses data bersih untuk SVM...")

    # 1. Load data mentah dan lakukan kalibrasi
    df_raw = load_dan_bersihkan_data(file_csv)
    reflektansi, _, _ = kalibrasi_reflektansi(df_raw)
    
    # 2. Terapkan Hybrid Filter ke data terkalibrasi
    ref_filtered = np.zeros_like(reflektansi)
    for ch in range(len(KANAL_COLS)):
        ref_filtered[:, ch] = proses_hybrid_filter(reflektansi[:, ch])

    # 3. Gabungkan label identitas phantom dengan data yang sudah bersih
    # Ambil kolom label dari data asli
    df_bersih = df_raw[['Variasi', 'Pengukuran_Ke', 'Ulangan_Ke']].copy()
    
    # Masukkan nilai reflektansi terfilter (0.0 - 1.0) untuk ke-10 kanal
    for i, col in enumerate(KANAL_COLS):
        df_bersih[col] = np.round(ref_filtered[:, i], 5) # Dibulatkan 5 angka di belakang koma

    # 4. Simpan menjadi CSV
    out_csv = base_dir / 'final_dataset_bersih_svm.csv'
    df_bersih.to_csv(out_csv, index=False)
    
    print(f"SUKSES! Data bersih siap kirim dan telah disimpan di:\n   '{out_csv.name}'")
    print(f"   Total Data: {len(df_bersih)} baris dengan rentang nilai 0.0 - 1.0")

if __name__ == '__main__':
    main()
