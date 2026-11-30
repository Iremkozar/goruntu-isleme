import cv2
import numpy as np
import matplotlib.pyplot as plt
import os

# 1. Görüntüyü yükleme ve 2'nin katına ayarlama
image_files = [f for f in os.listdir('.') if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
if len(image_files) > 0:
    img = cv2.imread(image_files[0], cv2.IMREAD_GRAYSCALE)
    h, w = img.shape
    next_h = 2 ** int(np.ceil(np.log2(h)))
    next_w = 2 ** int(np.ceil(np.log2(w)))
    original_img = cv2.resize(img, (next_w, next_h), interpolation=cv2.INTER_CUBIC).astype(np.float32)
else:
    # Dosya yoksa sentetik test matrisi oluşturalım
    original_img = np.zeros((256, 256), dtype=np.float32)
    original_img[64:192, 64:192] = 200

# 2. Gürültü Ekleme (Gauss Gürültüsü)
np.random.seed(42)
noise = np.random.normal(0, 20, original_img.shape)
noisy_img = np.clip(original_img + noise, 0, 255)

# 3. Frekans Uzayına Geçiş (FFT) ve Eşik Filtresi ile Gürültü Temizleme
f_transform = np.fft.fft2(noisy_img)
f_shift = np.fft.fftshift(f_transform)

# Frekans uzayında eşikleme (Gürültü bileşenlerini bastırma)
magnitude = np.abs(f_shift)
threshold = np.mean(magnitude) * 1.2
f_shift_filtered = f_shift.copy()
f_shift_filtered[magnitude < threshold] = 0.0

# 4. Ters Kaydırma ve Ters DFT (IDFT) ile Görüntüyü Yeniden Üretme (DÜZELTİLDİ)
f_ishift = np.fft.ifftshift(f_shift_filtered)
reconstructed_img = np.fft.ifft2(f_ishift).real
reconstructed_img = np.clip(reconstructed_img, 0, 255)

# 5. Zero Mean Normalized Cross Correlation (ZMNCC) Metriği Hesaplama
def calculate_zmncc(img1, img2):
    i1 = img1.flatten().astype(np.float64)
    i2 = img2.flatten().astype(np.float64)
    
    mean1 = np.mean(i1)
    mean2 = np.mean(i2)
    
    numerator = np.sum((i1 - mean1) * (i2 - mean2))
    denominator = np.sqrt(np.sum((i1 - mean1)**2) * np.sum((i2 - mean2)**2))
    
    if denominator == 0:
        return 0.0
    return numerator / denominator

zmncc_score = calculate_zmncc(original_img, reconstructed_img)
print(f"Orijinal ile Yeniden Üretilmiş Görüntü Arası ZMNCC Skoru: {zmncc_score:.4f}")

# 6. Görselleştirme
plt.figure(figsize=(15, 5))

plt.subplot(1, 3, 1)
plt.imshow(original_img, cmap='gray')
plt.title("Orijinal Görüntü")
plt.axis('off')

plt.subplot(1, 3, 2)
plt.imshow(noisy_img, cmap='gray')
plt.title("Gürültülü Görüntü")
plt.axis('off')

plt.subplot(1, 3, 3)
plt.imshow(reconstructed_img, cmap='gray')
plt.title(f"Yeniden Üretilen (Filtrelenmiş)\nZMNCC: {zmncc_score:.4f}")
plt.axis('off')

plt.tight_layout()
plt.show()
