from pathlib import Path
import numpy as np
import pandas as pd

# Import modul lokal
from a_kalibrasi import load_dan_bersihkan_data, kalibrasi_reflektansi, KANAL_COLS
from b_hybrid_filter import proses_hybrid_filter


def hitung_snr(signal: np.ndarray) -> float:
    """Menghitung Signal-to-Noise Ratio (SNR) dalam skala desibel (dB).

    Persamaan: SNR = 20 * log10(mean / std)
    """
    mean_sig = np.mean(signal)
    std_sig = np.std(signal)

    if std_sig == 0 or mean_sig <= 0:
        return 0.0

    return 20.0 * np.log10(mean_sig / std_sig)


def main():
    base_dir = Path(__file__).resolve().parent
    file_csv = base_dir / 'Hasil_Data_Pengukuran_Phantom_Variasi.csv'

    if not file_csv.exists():
        print("❌ File CSV 'Hasil_Data_Pengukuran_Phantom_Variasi.csv' tidak ditemukan!")
        return

    print("\n" + "=" * 75)
    print("      PROGRAM EVALUASI METRIK SIGNAL-TO-NOISE RATIO (SNR)")
    print("=" * 75)

    # 1. Tahap Kalibrasi Data
    df_raw = load_dan_bersihkan_data(file_csv)
    reflektansi, dark_val, white_val = kalibrasi_reflektansi(df_raw)

    print(f"\n[1] HASIL KALIBRASI: {len(df_raw)} baris data terproses")

    # 2. Tahap Filtering Hybrid Kalman-Wavelet
    print("\n[2] MEMPROSES HYBRID KALMAN-WAVELET FILTERING...")
    ref_filtered = np.zeros_like(reflektansi)
    for ch_idx in range(len(KANAL_COLS)):
        ref_filtered[:, ch_idx] = proses_hybrid_filter(reflektansi[:, ch_idx])
    print("✔ Filtering Selesai!")

    # 3. Tahap Evaluasi Khusus Metrik SNR
    print("\n[3] HASIL EVALUASI SIGNAL-TO-NOISE RATIO (SNR) PER KANAL OPTIK")
    print("=" * 75)

    rekap_snr = []
    for ch_idx, col_name in enumerate(KANAL_COLS):
        snr_raw_list = []
        snr_filt_list = []

        # Kelompokkan data berdasarkan variasi phantom
        for _, group in df_raw.groupby('Variasi'):
            idx = group.index
            raw_group = reflektansi[idx, ch_idx]
            filt_group = ref_filtered[idx, ch_idx]

            if len(raw_group) < 2:
                continue

            snr_raw_list.append(hitung_snr(raw_group))
            snr_filt_list.append(hitung_snr(filt_group))

        mean_snr_raw = np.mean(snr_raw_list) if snr_raw_list else 0.0
        mean_snr_filt = np.mean(snr_filt_list) if snr_filt_list else 0.0
        delta_snr = mean_snr_filt - mean_snr_raw

        rekap_snr.append({
            'Kanal': col_name,
            'SNR Raw (dB)': round(mean_snr_raw, 2),
            'SNR Filtered (dB)': round(mean_snr_filt, 2),
            'ΔSNR (dB)': round(delta_snr, 2),
            'Target SNR (≥ 20 dB)': '✔ Lolos' if mean_snr_filt >= 20.0 else '⚠️ Belum',
            'Target ΔSNR (≥ 5 dB)': '✔ Lolos' if delta_snr >= 5.0 else '⚠️ Belum'
        })

    df_snr = pd.DataFrame(rekap_snr)
    print(df_snr.to_string(index=False))
    print("=" * 75)

    # Ringkasan Rata-Rata Keseluruhan Kanal
    print(f"• Rata-rata SNR Raw      : {df_snr['SNR Raw (dB)'].mean():.2f} dB")
    print(f"• Rata-rata SNR Filtered : {df_snr['SNR Filtered (dB)'].mean():.2f} dB")
    print(f"• Rata-rata Peningkatan  : {df_snr['ΔSNR (dB)'].mean():.2f} dB")

    # 4. Simpan Hasil Evaluasi SNR ke File CSV Terpisah
    out_csv = base_dir / 'tabel_evaluasi_snr.csv'
    df_snr.to_csv(out_csv, index=False)
    print(f"\n💾 Tabel khusus SNR berhasil disimpan ke: '{out_csv.name}'")


if __name__ == '__main__':
    main()
