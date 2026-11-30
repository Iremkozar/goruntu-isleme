import cv2
import numpy as np
from google.colab.patches import cv2_imshow
from google.colab import files

# 1. Tek kanallı (gri tonlamalı) bir resim yükleyin
print("Lütfen tek kanallı bir resim yükleyin:")
uploaded = files.upload()
filename = list(uploaded.keys())[0]

# Görüntüyü doğrudan gri (grayscale) olarak okuyoruz
img = cv2.imread(filename, cv2.IMREAD_GRAYSCALE)

# Görüntünün yükseklik (h) ve genişlik (w) değerlerini alalım
h, w = img.shape

# Üzerinde değişiklik yapacağımız boş bir kopya oluşturalım
img_processed = img.copy()

# 2. Satır ve sütunları döngü ile tek tek gezme
print("Pikseller döngü ile taranıyor ve 6-bit kuantalama uygulanıyor...")
for i in range(h):
    for j in range(w):
        # Pikselin parlaklık değerini al
        val = int(img_processed[i, j])
        
        # Parlaklığı 4'e bölüp tekrar 4 ile çarpıyoruz (6-bit etkisi)
        # Bu işlem en düşük 2 biti sıfırlar.
        new_val = (val // 4) * 4
        
        # Yeni değeri piksele yaz
        img_processed[i, j] = new_val

# 3. Sonucu diske kaydedelim
cv2.imwrite('6_bit_donusturulmus.jpg', img_processed)
print("İşlem tamamlandı! '6_bit_donusturulmus.jpg' olarak kaydedildi.")

# 4. Orijinal ve İşlenmiş Hali Kıyaslamak İçin Gösterelim
print("\n--- Orijinal Görüntü (8-bit) ---")
cv2_imshow(img)

print("\n--- İşlenmiş Görüntü (6-bit Etkili / Kuantalanmış) ---")
cv2_imshow(img_processed)
