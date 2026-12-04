#ifndef HYBRID_FILTER_BATCH_H
#define HYBRID_FILTER_BATCH_H

#include <Arduino.h>
#include <math.h>

class HybridFilterBatch {
  private:
    float Q; 
    float R; 
    float P_init; 
    float wav_th_factor;

    void swap(float &a, float &b) { float t = a; a = b; b = t; }
    
    float get_median(float a, float b, float c) {
        float arr[3] = {a, b, c};
        if (arr[0] > arr[1]) swap(arr[0], arr[1]);
        if (arr[1] > arr[2]) swap(arr[1], arr[2]);
        if (arr[0] > arr[1]) swap(arr[0], arr[1]);
        return arr[1]; 
    }

  public:
    HybridFilterBatch(float q = 0.00001, float r = 10.0, float p = 1.0, float th_factor = 0.02) {
        Q = q; 
        R = r; 
        P_init = p; 
        wav_th_factor = th_factor;
    }

    float processBatch(float sinyal[5]) {
        // TAHAP 1: MOVING AVERAGE
        float f_ma[5];
        f_ma[0] = (sinyal[0] + sinyal[0] + sinyal[1]) / 3.0; 
        f_ma[1] = (sinyal[0] + sinyal[1] + sinyal[2]) / 3.0;
        f_ma[2] = (sinyal[1] + sinyal[2] + sinyal[3]) / 3.0;
        f_ma[3] = (sinyal[2] + sinyal[3] + sinyal[4]) / 3.0;
        f_ma[4] = (sinyal[3] + sinyal[4] + sinyal[4]) / 3.0;

        // TAHAP 2: WAVELET DENOISING
        float padded[6] = {f_ma[0], f_ma[1], f_ma[2], f_ma[3], f_ma[4], f_ma[4]};
        float cA[3], cD[3];
        const float SQRT2 = 1.41421356237;
        
        for(int i=0; i<3; i++) {
            cA[i] = (padded[2*i] + padded[2*i + 1]) / SQRT2;
            cD[i] = (padded[2*i] - padded[2*i + 1]) / SQRT2;
        }

        float abs_cD[3] = {abs(cD[0]), abs(cD[1]), abs(cD[2])};
        float sigma = get_median(abs_cD[0], abs_cD[1], abs_cD[2]) / 0.6745;
        if (sigma == 0.0) sigma = 1e-4;

        // PERBAIKAN: Rumus yang sebelumnya menggunakan '-' telah dikembalikan menjadi operator kali '*'
        float threshold = sigma * sqrt(2.0 * 1.6094379) * wav_th_factor;

        for(int i=0; i<3; i++) {
            if (abs(cD[i]) < threshold) {
                cD[i] = 0.0;
            } else {
                cD[i] = (cD[i] > 0.0) ? (cD[i] - threshold) : (cD[i] + threshold);
            }
        }

        float f_wavelet[5];
        f_wavelet[0] = (cA[0] + cD[0]) / SQRT2;
        f_wavelet[1] = (cA[0] - cD[0]) / SQRT2;
        f_wavelet[2] = (cA[1] + cD[1]) / SQRT2;
        f_wavelet[3] = (cA[1] - cD[1]) / SQRT2;
        f_wavelet[4] = (cA[2] + cD[2]) / SQRT2;

        // TAHAP 3: KALMAN FILTER
        float x = f_wavelet[0]; 
        float P = P_init;
        
        for (int i = 0; i < 5; i++) {
            float P_prior = P + Q;
            float K = P_prior / (P_prior + R);
            x = x + K * (f_wavelet[i] - x);
            // PERBAIKAN: Format pengali Kalman Filter
            P = (1.0 - K) * P_prior;
        }

        if (x < 0.0) x = 0.0;
        if (x > 1.0) x = 1.0;

        return x; 
    }
};
