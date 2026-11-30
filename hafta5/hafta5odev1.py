import cv2
import matplotlib.pyplot as plt
from google.colab import files

# 1. Dosya yükleme penceresi aç
print("Lütfen orijinal renkli tuğla fotoğrafınızı seçin:")
uploaded = files.upload()

# 2. Yüklenen dosyayı doğrudan yakala ve renkli olarak oku
for filename in uploaded.keys():
    # cv2.IMREAD_COLOR bayrağı ile kesinlikle renkli (3 kanallı) okuyoruz
    color_img_bgr = cv2.imread(filename, cv2.IMREAD_COLOR)
    
    # Renklerin doğru görünmesi için BGR'den RGB'ye çeviriyoruz
    color_img_rgb = cv2.cvtColor(color_img_bgr, cv2.COLOR_BGR2RGB)
    
    # 3. Orijinal Renkli Görseli Ekrana Basma
    plt.figure(figsize=(7, 5))
    plt.imshow(color_img_rgb)
    plt.axis('off')
    plt.title("Orijinal Renkli Tuğla Görseli")
    plt.show()
    
    # 4. R, G, B Kanalları İçin Ayrı Ayrı Histogram Çıkarma
    channels = cv2.split(color_img_bgr)
    colors = ('b', 'g', 'r')
    channel_names = ('Mavi Kanal (Blue)', 'Yeşil Kanal (Green)', 'Kırmızı Kanal (Red)')

    plt.figure(figsize=(10, 4))
    plt.title("Renkli Görselin B, G, R Kanal Histogramları")
    plt.xlabel("Piksel Değeri (0 - 255)")
    plt.ylabel("Piksel Sayısı")

    for channel, col, name in zip(channels, colors, channel_names):
        hist = cv2.calcHist([channel], [0], None, [256], [0, 256])
        plt.plot(hist, color=col, label=name)
        plt.xlim([0, 256])

    plt.legend()
    plt.grid(True)
    plt.show()
    break
