from pathlib import Path
import numpy as np
import pandas as pd

# Import modul lokal
from a_kalibrasi import load_dan_bersihkan_data, kalibrasi_reflektansi, KANAL_COLS
from b_hybrid_filter import proses_hybrid_filter


def hitung_rsd(signal: np.ndarray) -> float:
    """Menghitung Relative Standard Deviation (RSD) dalam persen (%).

    Persamaan: RSD = (std / mean) * 100
    """
    mean_sig = np.mean(signal)
    std_sig = np.std(signal)

    if mean_sig == 0:
        return 0.0

    return (std_sig / mean_sig) * 100.0


def main():
    base_dir = Path(__file__).resolve().parent
    file_csv = base_dir / 'Hasil_Data_Pengukuran_Phantom_Variasi.csv'

    if not file_csv.exists():
        print("❌ File CSV 'Hasil_Data_Pengukuran_Phantom_Variasi.csv' tidak ditemukan!")
        return

    print("\n" + "=" * 75)
    print("      PROGRAM EVALUASI METRIK RELATIVE STANDARD DEVIATION (RSD)")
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

    # 3. Tahap Evaluasi Khusus Metrik RSD
    print("\n[3] HASIL EVALUASI STABILITAS SINYAL (RSD) PER KANAL OPTIK")
    print("=" * 75)

    rekap_rsd = []
    for ch_idx, col_name in enumerate(KANAL_COLS):
        rsd_raw_list = []
        rsd_filt_list = []

        # Kelompokkan data berdasarkan variasi phantom
        for _, group in df_raw.groupby('Variasi'):
            idx = group.index
            raw_group = reflektansi[idx, ch_idx]
            filt_group = ref_filtered[idx, ch_idx]

            if len(raw_group) < 2:
                continue

            rsd_raw_list.append(hitung_rsd(raw_group))
            rsd_filt_list.append(hitung_rsd(filt_group))

        mean_rsd_raw = np.mean(rsd_raw_list) if rsd_raw_list else 0.0
        mean_rsd_filt = np.mean(rsd_filt_list) if rsd_filt_list else 0.0
        delta_rsd = mean_rsd_filt - mean_rsd_raw

        rekap_rsd.append({
            'Kanal': col_name,
            'RSD Raw (%)': round(mean_rsd_raw, 2),
            'RSD Filtered (%)': round(mean_rsd_filt, 2),
            'ΔRSD (%)': round(delta_rsd, 2),
            'Target Stabilitas (RSD ≤ 5%)': '✔ Lolos' if mean_rsd_filt <= 5.0 else '⚠️ Belum'
        })

    df_rsd = pd.DataFrame(rekap_rsd)
    print(df_rsd.to_string(index=False))
    print("=" * 75)

    # Ringkasan Rata-Rata Keseluruhan Kanal
    print(f"• Rata-rata RSD Raw      : {df_rsd['RSD Raw (%)'].mean():.2f}%")
    print(f"• Rata-rata RSD Filtered : {df_rsd['RSD Filtered (%)'].mean():.2f}%")
    print(f"• Penurunan Fluktuasi    : {abs(df_rsd['ΔRSD (%)'].mean()):.2f}%")

    # 4. Simpan Hasil Evaluasi RSD ke File CSV Terpisah
    out_csv = base_dir / 'tabel_evaluasi_rsd.csv'
    df_rsd.to_csv(out_csv, index=False)
    print(f"\n💾 Tabel khusus RSD berhasil disimpan ke: '{out_csv.name}'")


if __name__ == '__main__':
    main()
