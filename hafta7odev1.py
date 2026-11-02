%%writefile sinus_generator.cpp
#include <iostream>
#include <vector>
#include <cmath>
#include <stdexcept>

// Vektör boyutunun 2'nin kuvveti olup olmadığını kontrol eden yardımcı fonksiyon (Bitwise operation)
bool isPowerOfTwo(size_t n) {
    return (n > 0) && ((n & (n - 1)) == 0);
}

/**
 * Sinüsoidal vektör doldurma fonksiyonu
 * @param vec: Doldurulacak vektör (Boyutu 2'nin kuvveti olmalı)
 * @param amplitude: Genlik (A)
 * @param frequency: Frekans (f - Hz cinsinden)
 * @param phase: Faz açısı (Radyan cinsinden)
 * @param total_duration: Sinyalin kapsadığı toplam süre (saniye)
 */
void generateSinusoid(std::vector<double>& vec, double amplitude, double frequency, double phase, double total_duration) {
    size_t n = vec.size();
    
    if (!isPowerOfTwo(n)) {
        throw std::invalid_argument("Hata: Vektör boyutu 2'nin kuvveti olmalıdır! (Örn: 512, 1024, 2048)");
    }

    double dt = total_duration / n; // Örnekleme aralığı
    
    for (size_t i = 0; i < n; ++i) {
        double t = i * dt;
        // Sinüs formülü: y(t) = A * sin(2 * pi * f * t + phase)
        vec[i] = amplitude * std::sin(2.0 * M_PI * frequency * t + phase);
    }
}

int main() {
    // Boyut 2'nin kuvveti olmalı (Örn: 2^10 = 1024)
    size_t N = 1024;
    std::vector<double> signal_vector(N);

    double amplitude = 5.0;   // Genlik
    double frequency = 3.0;   // Frekans (3 Hz)
    double phase = M_PI / 4;  // Faz (45 derece / pi/4 radyan)
    double duration = 2.0;    // 2 saniyelik zaman penceresi

    try {
        generateSinusoid(signal_vector, amplitude, frequency, phase, duration);
        std::cout << "Basarili: Vektor " << N << " eleman ile dolduruldu." << std::endl;
        
        // Python ile görselleştirmek için ilk 10 değeri kontrol amaçlı yazdıralım
        std::cout << "Ilk 10 Ornek Degeri: ";
        for(int i = 0; i < 10; ++i) {
            std::cout << signal_vector[i] << " ";
        }
        std::cout << std::endl;
    } 
    catch (const std::exception& e) {
        std::cerr << e.what() << std::endl;
    }

    return 0;
}


!g++ -O3 sinus_generator.cpp -o sinus_generator
!./sinus_generator



import numpy as np
import matplotlib.pyplot as plt

def generate_sinusoid_py(n, amplitude, frequency, phase, total_duration):
    if (n == 0) or (n & (n - 1) != 0):
        raise ValueError("Vektör boyutu 2'nin kuvveti olmalıdır!")
    
    t = np.linspace(0, total_duration, n, endpoint=False)
    signal = amplitude * np.sin(2 * np.pi * frequency * t + phase)
    return t, signal

# Parametreler
N = 1024          # 2'nin kuvveti (2^10)
A = 5.0           # Genlik
f = 3.0           # Frekans (Hz)
phi = np.pi / 4   # Faz (radyan)
duration = 2.0    # Süre (saniye)

t, wave = generate_sinusoid_py(N, A, f, phi, duration)

# Görselleştirme
plt.figure(figsize=(10, 5))
plt.plot(t, wave, label=f'Sinüs Dalgası (A={A}, f={f}Hz, $\phi$={phi:.2f})', color='purple', linewidth=2)
plt.title('2\'nin Kuvveti Boyutundaki Vektör ile Sinüsoidal Dalga Görselleştirmesi', fontsize=12)
plt.xlabel('Zaman (s)', fontsize=10)
plt.ylabel('Genlik', fontsize=10)
plt.axhline(0, color='gray', linestyle='--', linewidth=0.8)
plt.grid(True, linestyle=':', alpha=0.7)
plt.legend(loc='upper right')
plt.show()
