import cv2
import numpy as np
import matplotlib.pyplot as plt
from google.colab import files

# 1. Görüntüyü Colab'e yükle ve gri (tek kanallı) olarak aç
print("Lütfen düşük kontrastlı bir resim yükleyin:")
uploaded = files.upload()
image_name = list(uploaded.keys())[0]

# Görüntüyü gri tonlamalı olarak oku
gray_img = cv2.imread(image_name, cv2.IMREAD_GRAYSCALE)
height, width = gray_img.shape
total_pixels = height * width

# 2. 256-değerli Histogramı Hazır Fonksiyonsuz Çıkarma
histogram = [0] * 256

for i in range(height):
    for j in range(width):
        pixel_val = gray_img[i, j]
        histogram[pixel_val] += 1

# 3. Kümülatif Dağılım Fonksiyonunu (CDF) Hazır Fonksiyonsuz Hesaplama
cdf = [0] * 256
cdf[0] = histogram[0]
for i in range(1, 256):
    # DÜZELTME: cdf[i-1] ile histogram[i] arasına toplama (+) işareti eklendi
    cdf[i] = cdf[i - 1] + histogram[i]

# Sıfır olmayan ilk CDF değerini (cdf_min) bulma
cdf_min = 0
for val in cdf:
    if val > 0:
        cdf_min = val
        break

# 4. Histogram Eşitleme Dönüşüm Tablosunu (LUT) Oluşturma
lut = [0] * 256
denominator = total_pixels - cdf_min

for i in range(256):
    if denominator > 0:
        normalized = ((cdf[i] - cdf_min) / denominator) * 255.0
        lut[i] = int(round(normalized))
    else:
        lut[i] = 0

# 5. Yeni Eşitlenmiş Resmi Oluşturma
equalized_img = np.zeros((height, width), dtype=np.uint8)

for i in range(height):
    for j in range(width):
        original_pixel = gray_img[i, j]
        equalized_img[i, j] = lut[original_pixel]

# 6. Çıktı Resmini Kaydetme
output_filename = "esitlenmis_goruntu.jpg"
cv2.imwrite(output_filename, equalized_img)
print(f"\n-> Eşitlenmiş görüntü '{output_filename}' adı ile başarıyla kaydedildi!")

# 7. Sonuçları Görselleştirme
plt.figure(figsize=(14, 10))

plt.subplot(2, 2, 1)
plt.imshow(gray_img, cmap='gray', vmin=0, vmax=255)
plt.title('Orijinal Düşük Kontrastlı Görüntü')
plt.axis('off')

plt.subplot(2, 2, 2)
plt.plot(histogram, color='black')
plt.title('Orijinal Görüntü Histogramı')
plt.xlim([0, 256])
plt.grid(True, linestyle='--', alpha=0.6)

plt.subplot(2, 2, 3)
plt.imshow(equalized_img, cmap='gray', vmin=0, vmax=255)
plt.title('Histogram Eşitleme Sonrası')
plt.axis('off')

eq_histogram = [0] * 256
for i in range(height):
    for j in range(width):
        eq_histogram[equalized_img[i, j]] += 1

plt.subplot(2, 2, 4)
plt.plot(eq_histogram, color='blue')
plt.title('Eşitlenmiş Görüntü Histogramı')
plt.xlim([0, 256])
plt.grid(True, linestyle='--', alpha=0.6)

plt.tight_layout()
plt.show()
