%%writefile task5_frequency_filter.cpp
#include <iostream>
#include <vector>
#include <cmath>
#include <complex>

// 1. İleri DFT Fonksiyonu (Kompleks sonuç döndüren versiyon)
std::vector<std::complex<double>> computeDFT(const std::vector<double>& input) {
    int N = input.size();
    std::vector<std::complex<double>> X(N);
    for (int k = 0; k < N; ++k) {
        std::complex<double> sum(0.0, 0.0);
        for (int n = 0; n < N; ++n) {
            double angle = 2.0 * M_PI * k * n / N;
            std::complex<double> w(std::cos(angle), -std::sin(angle));
            sum += input[n] * w;
        }
        X[k] = sum;
    }
    return X;
}

// 2. Ters DFT (IDFT) Fonksiyonu
std::vector<double> computeIDFT(const std::vector<std::complex<double>>& X) {
    int N = X.size();
    std::vector<double> x(N);
    for (int n = 0; n < N; ++n) {
        std::complex<double> sum(0.0, 0.0);
        for (int k = 0; k < N; ++k) {
            double angle = 2.0 * M_PI * k * n / N;
            std::complex<double> w(std::cos(angle), std::sin(angle));
            sum += X[k] * w;
        }
        x[n] = sum.real() / N;
    }
    return x;
}

// 3. Frekans Eşik Filtresi (Threshold Filter)
std::vector<std::complex<double>> applyFrequencyThreshold(const std::vector<std::complex<double>>& X, double threshold) {
    int N = X.size();
    std::vector<std::complex<double>> filtered_X = X;
    for (int k = 0; k < N; ++k) {
        double magnitude = std::abs(X[k]) / N;
        if (magnitude < threshold) {
            filtered_X[k] = std::complex<double>(0.0, 0.0); // Eşik altındakileri sıfırla
        }
    }
    return filtered_X;
}

int main() {
    int N = 256; // Test için boyut
    std::vector<double> signal(N);
    double duration = 1.0;

    // 50 Hz sinyal üretimi
    for (int i = 0; i < N; ++i) {
        double t = i * (duration / N);
        signal[i] = 12.0 * std::sin(2.0 * M_PI * 50.0 * t);
    }

    auto dft_res = computeDFT(signal);
    auto filtered_dft = applyFrequencyThreshold(dft_res, 1.0); // Örn: Genliği 1.0 altındakileri filtrele
    auto reconstructed_signal = computeIDFT(filtered_dft);

    std::cout << "Frekans filtresi basariyla uygulandi ve sinyal yeniden uretildi." << std::endl;
    return 0;
}


import numpy as np
import matplotlib.pyplot as plt

# Parametreler
N = 1024
duration = 2.0
dt = duration / N
t = np.linspace(0, duration, N, endpoint=False)

# Bileşik Gürültülü Sinyal (30 Hz, A=5 ve 50 Hz, A=12)
np.random.seed(42)
s1 = 12.0 * np.sin(2 * np.pi * 50.0 * t) + np.random.normal(0, 1.8, size=N)
s2 = 5.0 * np.sin(2 * np.pi * 30.0 * t) + np.random.normal(0, 0.8, size=N)
combined_noisy = s1 + s2

# 1. İleri FFT
fft_vals = np.fft.fft(combined_noisy)

# 2. Frekans Eşik Filtresi Uygulama (Thresholding)
# Genliği toplam genliğe oranla eşik değerin altında kalan gürültü frekanslarını sıfırlayalım
threshold = 1.5 # Eşik değeri
magnitudes = np.abs(fft_vals) / N

filtered_fft = fft_vals.copy()
filtered_fft[magnitudes < threshold] = 0.0 # Eşik altı bileşenleri temizle

# 3. Ters FFT (IDFT) ile Sinyali Yeniden Üretme
reconstructed_signal = np.fft.ifft(filtered_fft).real

# --- GÖRSELLEŞTİRME ---
plt.figure(figsize=(14, 8))

# Zaman Uzayı Karşılaştırması (İlk 200 örnek)
plt.subplot(2, 1, 1)
plt.plot(t[:200], combined_noisy[:200], label='Gürültülü Bileşik Sinyal', color='lightcoral', alpha=0.8)
plt.plot(t[:200], reconstructed_signal[:200], label='Frekans Filtresi ile Yeniden Üretilen Sinyal', color='forestgreen', linewidth=2)
plt.title('Zaman Uzayında Gürültülü ve Filtrelenmiş (Yeniden Üretilmiş) Sinyal', fontsize=12)
plt.xlabel('Zaman (s)')
plt.ylabel('Genlik')
plt.grid(True, linestyle=':', alpha=0.7)
plt.legend(loc='upper right')

# Frekans Spektrumu ve Eşik Değeri
freqs = np.fft.fftfreq(N, d=dt)
plt.subplot(2, 1, 2)
plt.plot(freqs[:N//2], magnitudes[:N//2], label='Orijinal Spektrum (Gürültü Tabanı Dahil)', color='dodgerblue', alpha=0.7)
plt.axhline(threshold, color='crimson', linestyle='--', label=f'Eşik Değeri (Threshold = {threshold})')
plt.title('Frekans Uzayında Eşikleme (Thresholding) İşlemi', fontsize=12)
plt.xlabel('Frekans (Hz)')
plt.ylabel('Genlik')
plt.xlim(0, 70)
plt.grid(True, linestyle=':', alpha=0.7)
plt.legend(loc='upper right')

plt.tight_layout()
plt.show()
