from pathlib import Path
import numpy as np
import pandas as pd

# Import modul lokal
from a_kalibrasi import load_dan_bersihkan_data, kalibrasi_reflektansi, KANAL_COLS
from b_hybrid_filter import proses_hybrid_filter


def hitung_rmse(raw_signal: np.ndarray, filtered_signal: np.ndarray) -> float:
    """Menghitung Root Mean Square Error (RMSE)."""
    return float(np.sqrt(np.mean((raw_signal - filtered_signal) ** 2)))


def hitung_mae(raw_signal: np.ndarray, filtered_signal: np.ndarray) -> float:
    """Menghitung Mean Absolute Error (MAE)."""
    return float(np.mean(np.abs(raw_signal - filtered_signal)))


def main():
    base_dir = Path(__file__).resolve().parent
    file_csv = base_dir / 'Hasil_Data_Pengukuran_Phantom_Variasi.csv'

    if not file_csv.exists():
        print("❌ File CSV 'Hasil_Data_Pengukuran_Phantom_Variasi.csv' tidak ditemukan!")
        return

    print("\n" + "=" * 75)
    print("      PROGRAM EVALUASI METRIK GALAT SINYAL (RMSE & MAE)")
    print("=" * 75)

    # 1. Tahap Kalibrasi Data
    df_raw = load_dan_bersihkan_data(file_csv)
    reflektansi, _, _ = kalibrasi_reflektansi(df_raw)

    print(f"\n[1] HASIL KALIBRASI: {len(df_raw)} baris data terproses")

    # 2. Tahap Filtering Hybrid Kalman-Wavelet
    print("\n[2] MEMPROSES HYBRID KALMAN-WAVELET FILTERING...")
    ref_filtered = np.zeros_like(reflektansi)
    for ch_idx in range(len(KANAL_COLS)):
        ref_filtered[:, ch_idx] = proses_hybrid_filter(reflektansi[:, ch_idx])
    print("✔ Filtering Selesai!")

    # 3. Tahap Evaluasi Metrik RMSE & MAE
    print("\n[3] HASIL EVALUASI GALAT PER KANAL OPTIK")
    print("=" * 75)

    rekap_error = []
    for ch_idx, col_name in enumerate(KANAL_COLS):
        rmse_list = []
        mae_list = []

        # Kelompokkan data berdasarkan variasi phantom
        for _, group in df_raw.groupby('Variasi'):
            idx = group.index
            raw_group = reflektansi[idx, ch_idx]
            filt_group = ref_filtered[idx, ch_idx]

            if len(raw_group) < 2:
                continue

            rmse_list.append(hitung_rmse(raw_group, filt_group))
            mae_list.append(hitung_mae(raw_group, filt_group))

        mean_rmse = np.mean(rmse_list) if rmse_list else 0.0
        mean_mae = np.mean(mae_list) if mae_list else 0.0

        rekap_error.append({
            'Kanal': col_name,
            'RMSE (Reflektansi)': round(mean_rmse, 5),
            'MAE (Reflektansi)': round(mean_mae, 5)
        })

    df_error = pd.DataFrame(rekap_error)
    print(df_error.to_string(index=False))
    print("=" * 75)

    # Ringkasan Rata-Rata Keseluruhan Kanal
    print(f"• Rata-rata RMSE Keseluruhan : {df_error['RMSE (Reflektansi)'].mean():.5f}")
    print(f"• Rata-rata MAE Keseluruhan  : {df_error['MAE (Reflektansi)'].mean():.5f}")

    # 4. Simpan Hasil Evaluasi Error ke File CSV Terpisah
    out_csv = base_dir / 'tabel_evaluasi_rmse_mae.csv'
    df_error.to_csv(out_csv, index=False)
    print(f"\n💾 Tabel RMSE & MAE berhasil disimpan ke: '{out_csv.name}'")


if __name__ == '__main__':
    main()
