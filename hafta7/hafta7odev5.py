import numpy as np
import matplotlib.pyplot as plt

# Sinyal ve Zaman Parametreleri
N = 1024          # 2'nin kuvveti (2^10)
duration = 2.0    # Süre (saniye)
dt = duration / N
t = np.linspace(0, duration, N, endpoint=False)

# 1. Sinyal: Frekans = 50 Hz, Genlik = 12
A1, f1 = 12.0, 50.0
clean_signal_1 = A1 * np.sin(2 * np.pi * f1 * t)

# 2. Sinyal: Frekans = 30 Hz, Genlik = 5
A2, f2 = 5.0, 30.0
clean_signal_2 = A2 * np.sin(2 * np.pi * f2 * t)

# Gürültü Ekleme (%15 oranında, her sinyale kendi genliğine göre)
np.random.seed(42)
noise1 = np.random.normal(0, A1 * 0.15, size=N)
noise2 = np.random.normal(0, A2 * 0.15, size=N)

noisy_signal_1 = clean_signal_1 + noise1
noisy_signal_2 = clean_signal_2 + noise2

# İki gürültülü sinyali toplama
combined_noisy_signal = noisy_signal_1 + noisy_signal_2

# DFT (Harmonik Spektrum) Hesaplama Fonksiyonu
def get_harmonic_spectrum(signal):
    fft_vals = np.fft.rfft(signal)
    magnitudes = np.abs(fft_vals) / N
    magnitudes[1:] *= 2.0 # Tek taraflı spektrum genlik normalizasyonu
    frequencies = np.fft.rfftfreq(N, d=dt)
    return frequencies, magnitudes

# DFT Analizleri
freqs, spec_1 = get_harmonic_spectrum(noisy_signal_1)
_, spec_2 = get_harmonic_spectrum(noisy_signal_2)
_, spec_combined = get_harmonic_spectrum(combined_noisy_signal)

# --- GÖRSELLEŞTİRME ---
plt.figure(figsize=(14, 10))

# 1. Ayrı Ayrı Sinyallerin DFT Analizleri
plt.subplot(2, 1, 1)
plt.plot(freqs, spec_1, label='1. Sinyal (50 Hz, A=12 + Gürültü)', color='crimson', alpha=0.8)
plt.plot(freqs, spec_2, label='2. Sinyal (30 Hz, A=5 + Gürültü)', color='dodgerblue', alpha=0.8)
plt.title('Ayrı Ayrı Gürültülü Sinyallerin DFT (Harmonik) Analizleri', fontsize=12)
plt.xlabel('Frekans (Hz)', fontsize=10)
plt.ylabel('Genlik', fontsize=10)
plt.xlim(0, 70) # 30 Hz ve 50 Hz odaklı görünüm
plt.grid(True, linestyle=':', alpha=0.7)
plt.legend(loc='upper right')

# 2. Toplam Sinyal ve Toplam Sinyalın DFT Analizi
plt.subplot(2, 2, 3)
plt.plot(t[:200], combined_noisy_signal[:200], color='purple', linewidth=1.2) # İlk 200 örnek (dalga boyunu net görmek için)
plt.title('Toplanmış Bileşik Sinyal (Zaman Uzayı - Kesit)', fontsize=11)
plt.xlabel('Zaman (s)', fontsize=10)
plt.ylabel('Genlik', fontsize=10)
plt.grid(True, linestyle=':', alpha=0.7)

plt.subplot(2, 2, 4)
plt.plot(freqs, spec_combined, label='Toplam Sinyal Spektrumu', color='forestgreen', linewidth=1.5)
plt.title('Toplam Sinyalın DFT Analizi (Harmonik Vektörü)', fontsize=11)
plt.xlabel('Frekans (Hz)', fontsize=10)
plt.ylabel('Genlik', fontsize=10)
plt.xlim(0, 70)
plt.grid(True, linestyle=':', alpha=0.7)
plt.legend(loc='upper right')

plt.tight_layout()
plt.show()
