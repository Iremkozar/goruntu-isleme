import cv2
import numpy as np
import matplotlib.pyplot as plt

def compute_2d_dft_spectrum(img_path):
    # 1. Görseli gri tonlamalı olarak oku
    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError("Görsel okunamadı! Lütfen dosya adını kontrol edin.")
    
    h, w = img.shape
    
    # 2. En ve boyu 2'nin katı (Power of 2) olacak şekilde hesapla ve ayarla
    next_h = 2 ** int(np.ceil(np.log2(h)))
    next_w = 2 ** int(np.ceil(np.log2(w)))
    
    # Görüntü kalitesini korumak için cubic interpolasyon kullanarak boyutlandır
    processed_img = cv2.resize(img, (next_w, next_h), interpolation=cv2.INTER_CUBIC)
    
    print(f"Orijinal Boyut: {w} x {h}")
    print(f"2'nin Katına Ayarlanmış Boyut: {next_w} x {next_h}")
    
    # 3. 2D Ayrık Fourier Dönüşümü (2D-DFT / FFT)
    f_transform = np.fft.fft2(processed_img)
    
    # Sıfır frekans (DC) bileşenini merkeze kaydır (Shift)
    f_shift = np.fft.fftshift(f_transform)
    
    # Harmonik vektörünün genlik spektrumu (Dinamik aralığı sıkıştırmak için logaritmik ölçek)
    harmonic_spectrum = np.log(1.0 + np.abs(f_shift))
    
    return processed_img, harmonic_spectrum

# Fonksiyonu az önce yüklediğimiz görsel ile çalıştıralım
processed_image, spectrum_vector = compute_2d_dft_spectrum(image_filename)

# 4. Görselleştirme
plt.figure(figsize=(12, 6))

plt.subplot(1, 2, 1)
plt.imshow(processed_image, cmap='gray')
plt.title(f"En/Boyu 2'nin Katına Ayarlanmış Görsel\n({processed_image.shape[1]}x{processed_image.shape[0]})", fontsize=11)
plt.axis('off')

plt.subplot(1, 2, 2)
plt.imshow(spectrum_vector, cmap='magma')
plt.title("2D DFT Harmonik Spektrumu", fontsize=11)
plt.colorbar(label='Log(Genlik)')
plt.xlabel('Yatay Frekans ($k_x$)', fontsize=10)
plt.ylabel('Dikey Frekans ($k_y$)', fontsize=10)

plt.tight_layout()
plt.show()
