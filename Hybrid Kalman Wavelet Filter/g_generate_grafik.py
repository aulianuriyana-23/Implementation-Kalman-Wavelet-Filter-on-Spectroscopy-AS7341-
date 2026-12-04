from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

# Import modul lokal
from a_kalibrasi import load_dan_bersihkan_data, kalibrasi_reflektansi, KANAL_COLS
from b_hybrid_filter import proses_hybrid_filter


def buat_semua_grafik():
    base_dir = Path(__file__).resolve().parent
    file_csv = base_dir / 'Hasil_Data_Pengukuran_Phantom_Variasi.csv'
    
    if not file_csv.exists():
        print("❌ File CSV belum ada di folder!")
        return

    df = load_dan_bersihkan_data(file_csv)
    reflektansi, _, _ = kalibrasi_reflektansi(df)
    
    phantom_list = df['Variasi'].unique()
    print(f"\n🚀 Memproses {len(phantom_list)} variasi phantom...")

    for phantom_uji in phantom_list:
        idx_phantom = df[df['Variasi'] == phantom_uji].index

        ref_mentah = reflektansi[idx_phantom, :]
        ref_filtered = np.zeros_like(ref_mentah)

        for i_ch in range(len(KANAL_COLS)):
            ref_filtered[:, i_ch] = proses_hybrid_filter(ref_mentah[:, i_ch])

        mean_mentah = np.mean(ref_mentah, axis=0)
        mean_terfilter = np.mean(ref_filtered, axis=0)

        plt.figure(figsize=(12, 6))
        
        # Plot garis tipis (semua ulangan)
        for i in range(len(idx_phantom)):
            plt.plot(KANAL_COLS, ref_mentah[i, :], color='#1f77b4', alpha=0.15)
            plt.plot(KANAL_COLS, ref_filtered[i, :], color='#ff7f0e', alpha=0.3)

        # Plot garis tebal (rata-rata)
        plt.plot(KANAL_COLS, mean_mentah, color='navy', marker='o', linewidth=2, label='Rata-rata Mentah')
        plt.plot(KANAL_COLS, mean_terfilter, color='darkred', marker='s', linewidth=2, label='Rata-rata Terfilter')

        plt.title(f"Kurva Spektral AS7341 - Variasi: {phantom_uji}", fontsize=14, pad=15)
        plt.xlabel("Panjang Gelombang / Kanal Optik (nm)", fontsize=12, labelpad=10)
        plt.ylabel("Intensitas Reflektansi Terkalibrasi (0.0 - 1.0 a.u.)", fontsize=12, labelpad=10)
        plt.xticks(rotation=45, ha='right')
        plt.ylim(0, 1.1)
        plt.grid(True, linestyle='--', alpha=0.6)
        plt.legend(loc='lower right')
        plt.tight_layout()

        # Simpan grafik
        nama_file_grafik = f'grafik_{phantom_uji}.png'
        save_path = base_dir / nama_file_grafik
        plt.savefig(save_path, dpi=300)
        
        # Tampilkan grafik di layar
        plt.show()
        plt.close()
        
        print(f"Berhasil menampilkan & menyimpan: {nama_file_grafik}")


if __name__ == '__main__':
    buat_semua_grafik()
    print("SEMUA GRAFIK SELESAI DICETAK!")
