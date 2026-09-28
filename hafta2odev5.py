import cv2
import numpy as np
from google.colab.patches import cv2_imshow

# Önceki adımlardan 'img_gray' (gri tonlamalı resim) matrisinizin olduğunu varsayıyoruz.
# Eğer sıfırdan çalıştırıyorsanız:
# from google.colab import files
# uploaded = files.upload()
# img_gray = cv2.imread(list(uploaded.keys())[0], cv2.IMREAD_GRAYSCALE)

# 1. Tek seferde tüm piksellere (Piksel * 0.75) + 20 dönüşümünü uygulama
# Taşma ve veri tipi hatalarını önlemek için float32 ve np.clip kullanıyoruz
processed_img = np.clip(img_gray.astype(np.float32) * 0.75 + 20, 0, 255).astype(np.uint8)

# 2. Orijinal görüntü ile işlenmiş görüntü arasındaki farkı hesaplama (Absolute Difference)
# Bu fonksiyon iki resim arasındaki piksel değişim miktarını mutlak değer olarak gösterir.
diff_img = cv2.absdiff(img_gray, processed_img)

# 3. Sonuçları Ekranda Gösterme
print("--- 1. Orijinal Görüntü ---")
cv2_imshow(img_gray)

print("\n--- 2. Dönüştürülmüş Görüntü ((Piksel * 0.75) + 20) ---")
cv2_imshow(processed_img)

print("\n--- 3. Orijinal ile İşlenmiş Arasındaki Fark (Değişim Haritası) ---")
cv2_imshow(diff_img)
