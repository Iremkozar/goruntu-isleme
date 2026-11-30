%%writefile dft_analysis.cpp
#include <iostream>
#include <vector>
#include <cmath>
#include <complex>

/**
 * 1D Ayrık Fourier Dönüşümü (DFT) ile harmonik (genlik spektrumu) vektörünü hesaplar.
 * @param input: Zaman uzayındaki giriş vektörü (Boyutu 2'nin kuvveti)
 * @return std::vector<double>: Frekans uzayındaki tek taraflı genlik spektrumu
 */
std::vector<double> computeHarmonicVector(const std::vector<double>& input) {
    int N = input.size();
    // Nyquist teoremi gereği spektrum N/2'ye kadar simetriktir, bu yüzden yarı boyut yeterlidir.
    std::vector<double> magnitudes(N / 2);

    for (int k = 0; k < N / 2; ++k) {
        double real_sum = 0.0;
        double imag_sum = 0.0;
        
        for (int n = 0; n < N; ++n) {
            double angle = 2.0 * M_PI * k * n / N;
            real_sum += input[n] * std::cos(angle);
            imag_sum -= input[n] * std::sin(angle); // Euler formülü e^(-j*angle)
        }

        // Genlik (Magnitude) hesaplama ve normalizasyon
        double mag = std::sqrt(real_sum * real_sum + imag_sum * imag_sum) / N;
        
        // Tek taraflı spektrum genlik korunumu için DC dışındaki bileşenler 2 ile çarpılır
        if (k > 0) {
            mag *= 2.0;
        }
        magnitudes[k] = mag;
    }

    return magnitudes;
}

int main() {
    // Test amaçlı 8 elemanlı kısa bir sinyal
    std::vector<double> test_signal = {0.0, 1.0, 0.0, -1.0, 0.0, 1.0, 0.0, -1.0};
    
    auto harmonics = computeHarmonicVector(test_signal);

    std::cout << "Harmonik Vektoru (Genlikler): ";
    for (double h : harmonics) {
        std::cout << h << " ";
    }
    std::cout << std::endl;

    return 0;
}



!g++ -O3 dft_analysis.cpp -o dft_analysis
!./dft_analysis



import numpy as np
import matplotlib.pyplot as plt

# Parametreler
N = 1024          # 2'nin kuvveti (2^10)
A = 5.0           # Genlik
f = 3.0           # Frekans (3 Hz)
duration = 2.0    # Süre (saniye)
dt = duration / N

# 1. Zaman ekseni ve Sinyaller
t = np.linspace(0, duration, N, endpoint=False)
clean_signal = A * np.sin(2 * np.pi * f * t)

# Gürültü ekleme (%20 oranında)
np.random.seed(42)
noise = np.random.normal(0, A * 0.20, size=clean_signal.shape)
noisy_signal = clean_signal + noise

# 2. DFT (Harmonik Vektörü) Hesaplama Fonksiyonu (Python karşılığı)
def get_harmonic_spectrum(signal):
    N = len(signal)
    # NumPy rfft fonksiyonu gerçel sinyaller için optimize edilmiş tek taraflı FFT hesaplar
    fft_vals = np.fft.rfft(signal)
    magnitudes = np.abs(fft_vals) / N
    magnitudes[1:] *= 2.0 # Tek taraflı spektrum genlik dengelemesi
    
    # Frekans eksenini oluşturma
    frequencies = np.fft.rfftfreq(N, d=dt)
    return frequencies, magnitudes

freqs, clean_harmonics = get_harmonic_spectrum(clean_signal)
_, noisy_harmonics = get_harmonic_spectrum(noisy_signal)

# 3. Görselleştirme
plt.figure(figsize=(12, 6))

plt.plot(freqs, noisy_harmonics, label='Gürültülü Sinyal Harmonikleri', color='lightcoral', alpha=0.8, linewidth=1.5)
plt.plot(freqs, clean_harmonics, label='Gürültülü Sinyal Harmonikleri', color='dodgerblue', linewidth=2) # Etiket çakışması önlemi
# Doğru etiketleme için tekrar düzenleyelim:
plt.clf()

plt.figure(figsize=(12, 6))
plt.plot(freqs, noisy_harmonics, label='Gürültülü Sinyal Spektrumu', color='crimson', alpha=0.7, linewidth=1.2)
plt.plot(freqs, clean_harmonics, label='Gürültüsüz (Temiz) Sinyal Spektrumu', color='dodgerblue', linewidth=2.5)

plt.title('Temiz ve Gürültülü Sinyallerin DFT (Frekans Uzayı) Karşılaştırması', fontsize=12)
plt.xlabel('Frekans (Hz)', fontsize=10)
plt.ylabel('Genlik (Harmonik Büyüklüğü)', fontsize=10)
plt.xlim(0, 20) # 3 Hz temel frekansımızı net görmek için x eksenini sınırlandıralım
plt.grid(True, linestyle=':', alpha=0.7)
plt.legend(loc='upper right')
plt.show()
