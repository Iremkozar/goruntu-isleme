import cv2
import numpy as np
import matplotlib.pyplot as plt
from google.colab import files

# 1. Üzerinde Salt-and-Pepper (Tuz ve Biber) gürültüsü olan fotoğrafı Colab'e yükle
print("Lütfen üzeride tuz ve biber (salt-and-pepper) gürültüsü olan bir fotoğraf yükleyin:")
uploaded = files.upload()
image_name = list(uploaded.keys())[0]

# Resmi oku, gri tonlamaya çevir
noisy_img = cv2.imread(image_name, cv2.IMREAD_GRAYSCALE)

# Büyük fotoğraflarda manuel döngünün hızlanması için gerekirse yeniden boyutlandırma (isteğe bağlı)
if max(noisy_img.shape) > 512:
    scale = 512 / max(noisy_img.shape)
    noisy_img = cv2.resize(noisy_img, (int(noisy_img.shape[1] * scale), int(noisy_img.shape[0] * scale)))

height, width = noisy_img.shape
print(f"-> Gürültülü fotoğraf başarıyla yüklendi! Boyut: {width}x{height}")


# ==========================================
# 2. YÖNTEM: OpenCV Hazır Medyan Filtresi (5x5)
# ==========================================
# cv2.medianBlur fonksiyonu ile hazır filtreleme
opencv_median_img = cv2.medianBlur(noisy_img, 5)


# ==========================================
# 3. YÖNTEM: Hazır Fonksiyonsuz 5x5 Manuel Medyan Filtresi
# ==========================================
def manual_median_filter_5x5(img):
    h, w = img.shape
    # 5x5 filtre için kenarlardan 2 piksel padding yapılır (5 // 2 = 2)
    pad = 2
    # Kenar taşmalarını önlemek için mode='edge' (en dıştaki pikselleri kopyalama) kullanıyoruz
    padded_img = np.pad(img, pad_width=pad, mode='edge')
    output_img = np.zeros((h, w), dtype=np.uint8)
    
    # Piksel matrisini 5x5 pencerelerle tarama
    for i in range(h):
        for j in range(w):
            # 5x5'lik komşuluk penceresini al
            window = padded_img[i:i+5, j:j+5]
            
            # Penceredeki 25 elemanı düzleştirip (flatten) küçükten büyüğe sırala
            flat_window = window.flatten()
            flat_window.sort()
            
            # 25 elemanlı dizinin ortanca (median) elemanını seç (12. indeks ortasıdır)
            median_val = flat_window[12]
            
            output_img[i, j] = median_val
            
    return output_img

print("5x5 Manuel Medyan Filtresi uygulanıyor (görüntü boyutuna göre birkaç saniye sürebilir)...")
manual_median_img = manual_median_filter_5x5(noisy_img)
print("-> Manuel filtreleme başarıyla tamamlandı!")


# ==========================================
# 4. Sonuçları Görselleştirme ve Karşılaştırma
# ==========================================
plt.figure(figsize=(14, 6))

plt.subplot(1, 3, 1)
plt.imshow(noisy_img, cmap='gray', vmin=0, vmax=255)
plt.title('Yüklenen Gürültülü Fotoğraf\n(Salt-and-Pepper)')
plt.axis('off')

plt.subplot(1, 3, 2)
plt.imshow(opencv_median_img, cmap='gray', vmin=0, vmax=255)
plt.title('OpenCV Hazır Medyan (5x5)')
plt.axis('off')

plt.subplot(1, 3, 3)
plt.imshow(manual_median_img, cmap='gray', vmin=0, vmax=255)
plt.title('Manuel Yazılan Medyan (5x5)')
plt.axis('off')

plt.tight_layout()
plt.show()
