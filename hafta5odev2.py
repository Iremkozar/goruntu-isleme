import cv2
import numpy as np
import matplotlib.pyplot as plt
import os

# 1. Yüklenen renkli görseli bulma ve okuma
img_path = None
for f in os.listdir('/content/'):
    if f.lower().endswith(('.png', '.jpg', '.jpeg')) and not f.startswith('res_') and f != '.ipynb_checkpoints':
        img_path = os.path.join('/content/', f)
        break

if img_path:
    color_img_bgr = cv2.imread(img_path, cv2.IMREAD_COLOR)
else:
    # Görsel bulunamazsa test için renkli bir matris oluşturalım
    color_img_bgr = np.zeros((300, 300, 3), dtype=np.uint8)
    color_img_bgr[:, :, 0] = 100  # Mavi
    color_img_bgr[:, :, 1] = 150  # Yeşil
    color_img_bgr[:, :, 2] = 200  # Kırmızı

# Matplotlib için BGR formatını RGB'ye çevirme
color_img_rgb = cv2.cvtColor(color_img_bgr, cv2.COLOR_BGR2RGB)

# Orijinal renkli görseli ekrana basma
plt.figure(figsize=(7, 5))
plt.imshow(color_img_rgb)
plt.axis('off')
plt.title("Orijinal Renkli Görüntü")
plt.show()

# -------------------------------------------------------------
# 2. SIFIRDAN KENDİ HİSTOGRAM FONKSİYONUMUZ (calcHist alternatifi)
# -------------------------------------------------------------
def my_calc_hist(channel_matrix):
    # 256 uzunluğunda sıfırlarla dolu bir dizi oluşturuyoruz (0-255 arası tonlar için)
    hist = np.zeros(256, dtype=np.int32)
    rows, cols = channel_matrix.shape
    
    # Görüntü üzerindeki her pikseli tek tek gezerek frekansını sayıyoruz
    for i in range(rows):
        for j in range(cols):
            pixel_value = channel_matrix[i, j]
            hist[pixel_value] += 1
            
    return hist

# 3. Görseli B, G, R kanallarına ayırma
b_channel, g_channel, r_channel = cv2.split(color_img_bgr)

# Her kanal için ayrı ayrı kendi fonksiyonumuzu çalıştırma
hist_b = my_calc_hist(b_channel)
hist_g = my_calc_hist(g_channel)
hist_r = my_calc_hist(r_channel)

# 4. Sonuçları Grafik Üzerinde Çizdirme
plt.figure(figsize=(10, 4))
plt.title("Sıfırdan Yazılan Fonksiyon ile B, G, R Kanal Histogramları")
plt.xlabel("Piksel Değeri (0 - 255)")
plt.ylabel("Piksel Sayısı")

plt.plot(hist_b, color='blue', label='Mavi Kanal (Blue)')
plt.plot(hist_g, color='green', label='Yeşil Kanal (Green)')
plt.plot(hist_r, color='red', label='Kırmızı Kanal (Red)')

plt.xlim([0, 256])
plt.legend()
plt.grid(True)
plt.show()
