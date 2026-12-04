import pandas as pd
import numpy as np

KANAL_COLS = [
    'F1 (415nm)', 'F2 (445nm)', 'F3 (480nm)', 'F4 (515nm)',
    'F5 (555nm)', 'F6 (590nm)', 'F7 (630nm)', 'F8 (680nm)',
    'Clear', 'NIR'
]

def load_dan_bersihkan_data(file_path):
    """Membaca file CSV dan merapikan baris kosong dengan ffill"""
    df = pd.read_csv(file_path)
    df.columns = [str(col).strip() for col in df.columns]
    
    # Isi baris variasi yang kosong
    df['Variasi'] = df['Variasi'].astype(str).str.strip().replace(r'^\s*$', np.nan, regex=True).replace('nan', np.nan).ffill()
    if 'Keterangan' in df.columns:
        df['Keterangan'] = df['Keterangan'].astype(str).str.strip().replace(r'^\s*$', np.nan, regex=True).replace('nan', np.nan).ffill()
        
    df = df.dropna(subset=['F1 (415nm)'])
    return df

def kalibrasi_reflektansi(df):
    """Mengubah nilai intensitas mentah menjadi nilai Reflektansi (0.0 - 1.0)"""
    data_raw = df[KANAL_COLS].values
    dark_ref = np.min(data_raw, axis=0)
    white_ref = np.max(data_raw, axis=0)
    
    # Rumus Reflektansi
    reflektansi = (data_raw - dark_ref) / (white_ref - dark_ref + 1e-10)
    reflektansi = np.clip(reflektansi, 0.0, 1.0)
    
    return reflektansi, dark_ref, white_ref
