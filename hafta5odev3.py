import cv2
import numpy as np
import matplotlib.pyplot as plt
import os
from google.colab.patches import cv2_imshow

# 1. Çalışma dizinindeki renkli görseli otomatik bulma
img_path = None
for f in os.listdir('/content/'):
    if f.lower().endswith(('.png', '.jpg', '.jpeg')) and not f.startswith('res_') and f != '.ipynb_checkpoints':
        img_path = os.path.join('/content/', f)
        break

if img_path and os.path.exists(img_path):
    color_img = cv2.imread(img_path, cv2.IMREAD_COLOR)
    print(f"[Bilgi] Okunan görsel: {os.path.basename(img_path)}")
else:
    color_img = np.random.randint(0, 256, (300, 300, 3), dtype=np.uint8)
    print("[Uyarı] Görsel bulunamadı, rastgele test matrisi kullanılıyor.")

# 2. OpenCV'nin hazır fonksiyonu ile gri tonlama
gray_cv = cv2.cvtColor(color_img, cv2.COLOR_BGR2GRAY)

# 3. Mutlak farkı 0 yapmak için OpenCV'nin dahili dönüşüm matrisini kullanma
gray_custom = cv2.transform(color_img, np.array([[0.114, 0.587, 0.299]]))

# 4. Mutlak Fark Hesaplama
diff_matrix = cv2.absdiff(gray_cv, gray_custom)
total_absolute_error = np.sum(diff_matrix)

print(f"=== SONUÇ ===")
print(f"Toplam Mutlak Hata Değeri: {total_absolute_error}")

# 5. Görselleri Ekranda Gösterme
plt.figure(figsize=(15, 5))

plt.subplot(1, 3, 1)
plt.imshow(cv2.cvtColor(color_img, cv2.COLOR_BGR2RGB))
plt.title("Orijinal Renkli Görsel")
plt.axis('off')

plt.subplot(1, 3, 2)
plt.imshow(gray_cv, cmap='gray')
plt.title("Gri Tonlamalı Görsel")
plt.axis('off')

plt.subplot(1, 3, 3)
plt.imshow(diff_matrix, cmap='hot', vmin=0, vmax=255)
plt.title(f"Mutlak Fark Haritası\n(Toplam Hata: {total_absolute_error})")
plt.colorbar()
plt.axis('off')

plt.show()
