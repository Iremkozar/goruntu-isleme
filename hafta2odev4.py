import cv2
import numpy as np
import matplotlib.pyplot as plt
from google.colab.patches import cv2_imshow

# Önceki adımlardan 'img_gray' (gri tonlamalı resim) matrisinizin olduğunu varsayıyoruz.
# Eğer sıfırdan çalıştırıyorsanız:
# from google.colab import files
# uploaded = files.upload()
# img_gray = cv2.imread(list(uploaded.keys())[0], cv2.IMREAD_GRAYSCALE)

h, w = img_gray.shape

# 1. Resmi 4 eşit yatay parçaya bölme (4 Çekirdek / Parça)
num_parts = 4
chunk_h = h // num_parts

chunks = []
for i in range(num_parts):
    start_y = i * chunk_h
    # Son parça küsurat piksellerini de kapsasın
    end_y = (i + 1) * chunk_h if i < num_parts - 1 else h
    chunks.append(img_gray[start_y:end_y, :])

# 2. Her parça için parlaklık frekanslarını hesaplama (Hangi parlaklıktan kaç tane var?)
chunk_histograms = []

for idx, chunk in enumerate(chunks):
    # np.bincount 0 ile 255 arasındaki her bir parlaklık değerinin kaç kez geçtiğini sayar
    frequencies = np.bincount(chunk.ravel(), minlength=256)
    chunk_histograms.append(frequencies)
    
    # Konsola kısa bir özet yazdıralım
    en_cok_deger = np.argmax(frequencies)
    print(f"Parça {idx+1} -> Toplam Piksel: {chunk.size} | En Yoğun Parlaklık: {en_cok_deger} ({frequencies[en_cok_deger]} adet)")

# 3. Matplotlib ile Histogramı Çıkarma ve Çizdirme
plt.figure(figsize=(12, 6))

# Her parça için farklı renkler kullanarak histogram eğrilerini çizelim
colors = ['red', 'green', 'blue', 'purple']
for idx, frequencies in enumerate(chunk_histograms):
    plt.plot(frequencies, color=colors[idx], label=f'Parça {idx+1}', alpha=0.7, linewidth=1.5)

plt.title('Resmin 4 Parçasının Parlaklık Dağılımı (Histogram)', fontsize=14)
plt.xlabel('Parlaklık Seviyesi (0: Siyah, 255: Beyaz)', fontsize=12)
plt.ylabel('Piksel Sayısı (Frekans)', fontsize=12)
plt.legend()
plt.grid(True, linestyle='--', alpha=0.5)
plt.xlim([0, 255])
plt.show()

# 4. Parçaları görsel olarak da kontrol etmek için ekrana bastıralım
print("\n--- Bölünen 4 Parçanın Görselleri ---")
for idx, chunk in enumerate(chunks):
    print(f"Parça {idx+1}:")
    cv2_imshow(chunk)
