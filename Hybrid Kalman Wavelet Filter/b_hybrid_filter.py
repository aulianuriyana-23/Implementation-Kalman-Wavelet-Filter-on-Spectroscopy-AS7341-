import numpy as np
import pywt

def filter_dasar_ma(sinyal, window_size=3):
    """Moving Average sangat ringan"""
    if len(sinyal) < window_size:
        return sinyal
    return np.convolve(sinyal, np.ones(window_size)/window_size, mode='same')

def wavelet_only_filter(sinyal):
    """Wavelet Denoising dengan Threshold Sangat Kecil (Halus)"""
    if len(sinyal) < 4: 
        return sinyal
    
    w = pywt.Wavelet('db4')
    level_aman = max(1, min(pywt.dwt_max_level(len(sinyal), w.dec_len), 1)) 
    
    try:
        koefisien = pywt.wavedec(sinyal, w, level=level_aman, mode='smooth')
    except ValueError:
        return sinyal 
    
    sigma = np.median(np.abs(koefisien[-1])) / 0.6745
    if sigma == 0: 
        sigma = 1e-4  
        
    # Threshold diperkecil drastis (0.02) agar tidak merusak sinyal asli
    threshold = sigma * np.sqrt(2 * np.log(len(sinyal))) * 0.02 
    koefisien_th = [koefisien[0]] + [pywt.threshold(c, threshold, mode='soft') for c in koefisien[1:]]
    sinyal_w = pywt.waverec(koefisien_th, w, mode='smooth')
    
    return sinyal_w[:len(sinyal)] if len(sinyal_w) >= len(sinyal) else np.pad(sinyal_w, (0, len(sinyal) - len(sinyal_w)), mode='edge')

def kalman_manual_filter(sinyal):
    """Kalman Filter dengan Q sangat kecil & R besar (Sangat percaya data asli)"""
    if len(sinyal) < 2: 
        return sinyal
    
    x, P, Q, R = sinyal[0], 1.0, 0.00001, 10.0    
    hasil = np.zeros(len(sinyal), dtype=float)
    
    for i, z in enumerate(sinyal):
        P_prior = P + Q
        K = P_prior / (P_prior + R)
        x = x + K * (z - x)
        P = (1 - K) * P_prior
        hasil[i] = x
    return hasil

def proses_hybrid_filter(sinyal):
    """Pipeline Hybrid Super Ringan"""
    f_dasar = filter_dasar_ma(sinyal, window_size=3)
    f_wavelet = wavelet_only_filter(f_dasar)
    f_kalman = kalman_manual_filter(f_wavelet)
    return f_kalman
