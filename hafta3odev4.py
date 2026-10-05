import cv2
import numpy as np
import matplotlib.pyplot as plt
from google.colab import files

# 1. Kendi fotoğrafını Google Colab'e yükle
print("Lütfen filtrelenmesini istediğiniz bir fotoğraf yükleyin:")
uploaded = files.upload()
image_name = list(uploaded.keys())[0]

# Resmi oku ve tek kanallı (gri tonlamalı) formata dönüştür
original_img = cv2.imread(image_name, cv2.IMREAD_GRAYSCALE)
height, width = original_img.shape

# 2. Gerçek resmin üzerine test için rastgele gürültü (Noise) ekleyelim
noisy_img = original_img.copy().astype(np.float32)
noise = np.random.normal(0, 25, (height, width)) # Gauss gürültüsü
noisy_img = noisy_img + noise
noisy_img = np.clip(noisy_img, 0, 255).astype(np.uint8)

print("-> Fotoğraf yüklendi ve üzerine gürültü eklendi!")


# 3. Hazır Fonksiyonsuz 3x3 Ortalama Filtresi (Konvolüsyon)
def manual_mean_filter(img):
    h, w = img.shape
    # Kenar taşmalarını önlemek için 1 piksellik sıfır dolgusu (padding) yapıyoruz
    padded_img = np.pad(img, pad_width=1, mode='constant', constant_values=0)
    output_img = np.zeros((h, w), dtype=np.uint8)
    
    # 3x3 pencereler üzerinde dolaşarak konvolüsyon işlemi
    for i in range(h):
        for j in range(w):
            # 3x3 komşuluk bölgesini al
            region = padded_img[i:i+3, j:j+3]
            
            # Komşuluktaki piksellerin aritmetik ortalamasını hesapla
            mean_val = np.mean(region)
            
            # Çıktı matrisine yaz
            output_img[i, j] = int(round(mean_val))
            
    return output_img

print("3x3 Ortalama filtresi konvolüsyon ile uygulanıyor...")
filtered_img = manual_mean_filter(noisy_img)
print("-> Filtreleme başarıyla tamamlandı!")


# 4. Sonuçları Görselleştirme
plt.figure(figsize=(15, 5))

plt.subplot(1, 3, 1)
plt.imshow(original_img, cmap='gray', vmin=0, vmax=255)
plt.title('Orijinal Fotoğraf')
plt.axis('off')

plt.subplot(1, 3, 2)
plt.imshow(noisy_img, cmap='gray', vmin=0, vmax=255)
plt.title('Gürültü Eklenmiş Hali')
plt.axis('off')

plt.subplot(1, 3, 3)
plt.imshow(filtered_img, cmap='gray', vmin=0, vmax=255)
plt.title('3x3 Ortalama Filtresi Sonrası\n(Gürültü Bastırılmış)')
plt.axis('off')

plt.tight_layout()
plt.show()
