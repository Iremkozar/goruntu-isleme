import cv2
import numpy as np
import matplotlib.pyplot as plt
from google.colab import files

# 1. Görüntüyü Colab'e yükle ve tek kanallı (gri) olarak aç
uploaded = files.upload()
image_name = list(uploaded.keys())[0]

# cv2.IMREAD_GRAYSCALE bayrağı ile doğrudan tek kanallı olarak okuyoruz
gray_img = cv2.imread(image_name, cv2.IMREAD_GRAYSCALE)

# 2. Görüntüdeki minimum ve maksimum değerleri manuel / numpy fonksiyonuyla bulalım
# (Not: min_val ve max_val piksel şiddet sınırlarını verir)
min_val = np.min(gray_img)
max_val = np.max(gray_img)

print(f"Bulunan Minimum Değer (I_min): {min_val}")
print(f"Bulunan Maksimum Değer (I_max): {max_val}")

# 3. Formülü uygulayarak [0, 255] aralığına doğrusal ölçekleme yapma
# Taşmaları önlemek ve hassasiyet için float32 kullanıyoruz
height, width = gray_img.shape
stretched_img = np.zeros((height, width), dtype=np.uint8)

# Paydadaki aralık sıfır olmasın diye kontrol (görüntü tamamen düz renkse)
if max_val - min_val > 0:
    for i in range(height):
        for j in range(width):
            # Formül: (Eski_Piksel - I_min) * (255 / (I_max - I_min))
            val = (int(gray_img[i, j]) - int(min_val)) * (255.0 / (int(max_val) - int(min_val)))
            
            # Değerin 0 ile 255 sınırları içinde kalmasını garantile (clipping)
            if val < 0:
                val = 0
            elif val > 255:
                val = 255
                
            stretched_img[i, j] = int(val)
else:
    # Eğer tüm pikseller aynı değerdeyse görüntü değiştirilemez
    stretched_img = gray_img.copy()

# Yeni resmin min ve max değerlerini kontrol edelim
print(f"Yeni Görüntü Min Değeri: {np.min(stretched_img)}")
print(f"Yeni Görüntü Max Değeri: {np.max(stretched_img)}")

# 4. İki görüntüyü yan yana karşılaştıralım
plt.figure(figsize=(12, 6))

plt.subplot(1, 2, 1)
plt.imshow(gray_img, cmap='gray', vmin=0, vmax=255)
plt.title(f'Orijinal Düşük Kontrastlı\n(Min: {min_val}, Max: {max_val})')
plt.axis('off')

plt.subplot(1, 2, 2)
plt.imshow(stretched_img, cmap='gray', vmin=0, vmax=255)
plt.title('Doğrusal Ölçeklenmiş [0, 255]\n(Kontrast Artırılmış)')
plt.axis('off')

plt.tight_layout()
plt.show()
