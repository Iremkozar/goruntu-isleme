%%writefile filter_signals.cpp
#include <iostream>
#include <vector>
#include <cmath>
#include <numeric>
#include <algorithm>

// 1D Gauss Filtresi Uygulama
std::vector<double> applyGaussianFilter(const std::vector<double>& input, int kernel_size, double sigma) {
    std::vector<double> output = input;
    int radius = kernel_size / 2;
    int n = input.size();

    // Gauss çekirdeğini (kernel) oluşturma
    std::vector<double> kernel(kernel_size);
    double sum = 0.0;
    for (int i = 0; i < kernel_size; ++i) {
        int x = i - radius;
        kernel[i] = std::exp(-(x * x) / (2.0 * sigma * sigma));
        sum += kernel[i];
    }
    // Normalize etme
    for (double& val : kernel) val /= sum;

    // Filtreyi sinyale uygulama (Sınır şartları için aynalama/sınırda tutma)
    for (int i = 0; i < n; ++i) {
        double weighted_sum = 0.0;
        double weight_sum_check = 0.0;
        for (int j = 0; j < kernel_size; ++j) {
            int idx = i + j - radius;
            if (idx >= 0 && idx < n) {
                weighted_sum += input[idx] * kernel[j];
                weight_sum_check += kernel[j];
            }
        }
        output[i] = weighted_sum / weight_sum_check;
    }
    return output;
}

// 1D Medyan Filtresi Uygulama
std::vector<double> applyMedianFilter(const std::vector<double>& input, int kernel_size) {
    std::vector<double> output = input;
    int radius = kernel_size / 2;
    int n = input.size();

    for (int i = 0; i < n; ++i) {
        std::vector<double> window;
        for (int j = -radius; j <= radius; ++j) {
            int idx = i + j;
            if (idx >= 0 && idx < n) {
                window.push_back(input[idx]);
            }
        }
        // Pencere içerisindeki değerleri sıralayıp ortancayı (median) seçme
        std::sort(window.begin(), window.end());
        output[i] = window[window.size() / 2];
    }
    return output;
}

int main() {
    // Test amaçlı küçük bir vektör
    std::vector<double> test_signal = {1.0, 1.2, 5.0, 1.1, 1.0, 0.9}; // 5.0 gürültü/aykırı değer olsun
    
    auto gauss_res = applyGaussianFilter(test_signal, 3, 1.0);
    auto median_res = applyMedianFilter(test_signal, 3);

    std::cout << "Orijinal: "; for(double v : test_signal) std::cout << v << " "; std::cout << std::endl;
    std::cout << "Gauss:    "; for(double v : gauss_res) std::cout << v << " "; std::cout << std::endl;
    std::cout << "Medyan:   "; for(double v : median_res) std::cout << v << " "; std::cout << std::endl;

    return 0;
}



!g++ -O3 filter_signals.cpp -o filter_signals
!./filter_signals



import numpy as np
import matplotlib.pyplot as plt

# 1. Sinüs ve Gürültü Üretimi (Önceki görevlerden)
N = 1024
A = 5.0
f = 3.0
phi = np.pi / 4
duration = 2.0

t = np.linspace(0, duration, N, endpoint=False)
clean_wave = A * np.sin(2 * np.pi * f * t + phi)

# Gürültü ekleme
np.random.seed(42) # Tekrarlanabilirlik için seed
noise = np.random.normal(0, A * 0.20, size=clean_wave.shape)
noisy_wave = clean_wave + noise

# 2. Filtreleme Fonksiyonları (Python karşılıkları)
def gaussian_filter_1d(signal, window_size=5, sigma=1.0):
    radius = window_size // 2
    x = np.arange(-radius, radius + 1)
    kernel = np.exp(-0.5 * (x / sigma) ** 2)
    kernel /= np.sum(kernel)
    return np.convolve(signal, kernel, mode='same')

def median_filter_1d(signal, window_size=5):
    padded = np.pad(signal, window_size // 2, mode='edge')
    filtered = np.zeros_like(signal)
    for i in range(len(signal)):
        filtered[i] = np.median(padded[i:i + window_size])
    return filtered

# Filtreleri uygulama
gauss_filtered = gaussian_filter_1d(noisy_wave, window_size=9, sigma=2.0)
median_filtered = median_filter_1d(noisy_wave, window_size=9)

# 3. Görselleştirme
plt.figure(figsize=(12, 8))

plt.subplot(2, 1, 1)
plt.plot(t, noisy_wave, label='Gürültülü Sinyal', color='lightcoral', alpha=0.7, linewidth=1)
plt.plot(t, gauss_filtered, label='Gauss Filtrelenmiş', color='darkorange', linewidth=2)
plt.plot(t, clean_wave, label='Orijinal Temiz Sinyal', color='black', linestyle='--', alpha=0.8)
plt.title('Gauss Filtresinin Gürültülü Sinyal Üzerindeki Etkisi', fontsize=11)
plt.xlabel('Zaman (s)')
plt.ylabel('Genlik')
plt.legend(loc='upper right')
plt.grid(True, linestyle=':', alpha=0.7)

plt.subplot(2, 1, 2)
plt.plot(t, noisy_wave, label='Gürültülü Sinyal', color='lightcoral', alpha=0.7, linewidth=1)
plt.plot(t, median_filtered, label='Medyan Filtrelenmiş', color='forestgreen', linewidth=2)
plt.plot(t, clean_wave, label='Orijinal Temiz Sinyal', color='black', linestyle='--', alpha=0.8)
plt.title('Medyan Filtresinin Gürültülü Sinyal Üzerindeki Etkisi', fontsize=11)
plt.xlabel('Zaman (s)')
plt.ylabel('Genlik')
plt.legend(loc='upper right')
plt.grid(True, linestyle=':', alpha=0.7)

plt.tight_layout()
plt.show()
