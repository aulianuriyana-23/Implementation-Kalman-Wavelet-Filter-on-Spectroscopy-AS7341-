from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Import modul lokal
from a_kalibrasi import load_dan_bersihkan_data, kalibrasi_reflektansi, KANAL_COLS
from b_hybrid_filter import proses_hybrid_filter


def hitung_snr(signal: np.ndarray) -> float:
    mean_sig = np.mean(signal)
    std_sig = np.std(signal)
    if std_sig == 0 or mean_sig <= 0:
        return 0.0
    return 20.0 * np.log10(mean_sig / std_sig)


def hitung_rsd(signal: np.ndarray) -> float:
    mean_sig = np.mean(signal)
    std_sig = np.std(signal)
    if mean_sig == 0:
        return 0.0
    return (std_sig / mean_sig) * 100.0


def hitung_rmse(raw_signal: np.ndarray, filtered_signal: np.ndarray) -> float:
    return float(np.sqrt(np.mean((raw_signal - filtered_signal) ** 2)))


def hitung_mae(raw_signal: np.ndarray, filtered_signal: np.ndarray) -> float:
    return float(np.mean(np.abs(raw_signal - filtered_signal)))


def buat_grafik_metrik():
    base_dir = Path(__file__).resolve().parent
    file_csv = base_dir / 'Hasil_Data_Pengukuran_Phantom_Variasi.csv'

    if not file_csv.exists():
        print("❌ File CSV 'Hasil_Data_Pengukuran_Phantom_Variasi.csv' tidak ditemukan!")
        return

    print("\nMemproses kalkulasi metrik dan pembuatan 4 grafik evaluasi...")

    # 1. Kalibrasi Data
    df_raw = load_dan_bersihkan_data(file_csv)
    reflektansi, _, _ = kalibrasi_reflektansi(df_raw)

    # 2. Filtering Hybrid
    ref_filtered = np.zeros_like(reflektansi)
    for ch_idx in range(len(KANAL_COLS)):
        ref_filtered[:, ch_idx] = proses_hybrid_filter(reflektansi[:, ch_idx])

    # 3. Hitung Rata-rata Metrik Per Kanal
    rekap_snr_raw, rekap_snr_filt = [], []
    rekap_rsd_raw, rekap_rsd_filt = [], []
    rekap_rmse, rekap_mae = [], []

    for ch_idx, col_name in enumerate(KANAL_COLS):
        snr_r_list, snr_f_list = [], []
        rsd_r_list, rsd_f_list = [], []
        rmse_list, mae_list = [], []

        for _, group in df_raw.groupby('Variasi'):
            idx = group.index
            raw_grp = reflektansi[idx, ch_idx]
            filt_grp = ref_filtered[idx, ch_idx]

            if len(raw_grp) < 2:
                continue

            snr_r_list.append(hitung_snr(raw_grp))
            snr_f_list.append(hitung_snr(filt_grp))
            rsd_r_list.append(hitung_rsd(raw_grp))
            rsd_f_list.append(hitung_rsd(filt_grp))
            rmse_list.append(hitung_rmse(raw_grp, filt_grp))
            mae_list.append(hitung_mae(raw_grp, filt_grp))

        rekap_snr_raw.append(np.mean(snr_r_list))
        rekap_snr_filt.append(np.mean(snr_f_list))
        rekap_rsd_raw.append(np.mean(rsd_r_list))
        rekap_rsd_filt.append(np.mean(rsd_f_list))
        rekap_rmse.append(np.mean(rmse_list))
        rekap_mae.append(np.mean(mae_list))

    # 4. Plot 4 Subplot Grafik Batang
    fig, axes = plt.subplots(2, 2, figsize=(14, 10), dpi=300)
    x = np.arange(len(KANAL_COLS))
    width = 0.35

    # Subplot A: SNR (Mentah vs Terfilter)
    axes[0, 0].bar(x - width/2, rekap_snr_raw, width, label='SNR Mentah', color='#e74c3c')
    axes[0, 0].bar(x + width/2, rekap_snr_filt, width, label='SNR Terfilter', color='#2ecc71')
    axes[0, 0].axhline(y=20, color='blue', linestyle='--', linewidth=1.5, label='Target (≥ 20 dB)')
    axes[0, 0].set_title('A. Perbandingan Signal-to-Noise Ratio (SNR)', fontsize=12, fontweight='bold')
    axes[0, 0].set_ylabel('SNR (dB)', fontsize=10)
    axes[0, 0].set_xticks(x)
    axes[0, 0].set_xticklabels(KANAL_COLS, rotation=30)
    axes[0, 0].legend(loc='upper left')
    axes[0, 0].grid(axis='y', linestyle=':', alpha=0.6)

    # Subplot B: RSD (Mentah vs Terfilter)
    axes[0, 1].bar(x - width/2, rekap_rsd_raw, width, label='RSD Mentah', color='#e67e22')
    axes[0, 1].bar(x + width/2, rekap_rsd_filt, width, label='RSD Terfilter', color='#3498db')
    axes[0, 1].axhline(y=5, color='red', linestyle='--', linewidth=1.5, label='Target Stabilitas (≤ 5%)')
    axes[0, 1].set_title('B. Perbandingan Relative Standard Deviation (RSD)', fontsize=12, fontweight='bold')
    axes[0, 1].set_ylabel('RSD (%)', fontsize=10)
    axes[0, 1].set_xticks(x)
    axes[0, 1].set_xticklabels(KANAL_COLS, rotation=30)
    axes[0, 1].legend(loc='upper right')
    axes[0, 1].grid(axis='y', linestyle=':', alpha=0.6)

    # Subplot C: RMSE per Kanal
    axes[1, 0].bar(x, rekap_rmse, width*1.2, color='#9b59b6', edgecolor='black', alpha=0.85)
    axes[1, 0].set_title('C. Galat Root Mean Square Error (RMSE)', fontsize=12, fontweight='bold')
    axes[1, 0].set_ylabel('RMSE (Skala Reflektansi)', fontsize=10)
    axes[1, 0].set_xticks(x)
    axes[1, 0].set_xticklabels(KANAL_COLS, rotation=30)
    axes[1, 0].grid(axis='y', linestyle=':', alpha=0.6)

    # Subplot D: MAE per Kanal
    axes[1, 1].bar(x, rekap_mae, width*1.2, color='#34495e', edgecolor='black', alpha=0.85)
    axes[1, 1].set_title('D. Galat Mean Absolute Error (MAE)', fontsize=12, fontweight='bold')
    axes[1, 1].set_ylabel('MAE (Skala Reflektansi)', fontsize=10)
    axes[1, 1].set_xticks(x)
    axes[1, 1].set_xticklabels(KANAL_COLS, rotation=30)
    axes[1, 1].grid(axis='y', linestyle=':', alpha=0.6)

    plt.tight_layout()

    # Simpan File & Tampilkan Pop-Up
    save_path = base_dir / 'grafik_evaluasi_metrik.png'
    plt.savefig(save_path, dpi=300)
    print(f"✅ Grafik berhasil disimpan ke: '{save_path.name}'")
    
    plt.show()
    plt.close()


if __name__ == '__main__':
    buat_grafik_metrik()
    print("PEMBUATAN GRAFIK METRIK SELESAI!")
