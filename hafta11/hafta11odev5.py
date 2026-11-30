import os
import cv2
import numpy as np
import matplotlib.pyplot as plt

# 1. Görseli yükle (dizindeki ilk uygun görseli alır; yoksa sentetik örnek üretir)
image_files = [
    f for f in os.listdir(".")
    if f.lower().endswith((".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"))
    and not f.startswith(("lbp_", "hog_", "sift_", "orb_"))
]

if image_files:
    img_path = image_files[0]
    bgr_img = cv2.imread(img_path)
    gray_img = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2GRAY)
    print(f"Kullanılan görsel: {img_path} ({gray_img.shape[1]}x{gray_img.shape[0]})")
else:
    print("Görsel bulunamadı, test için sentetik geometrik görüntü oluşturuldu.")
    gray_img = np.zeros((300, 300), dtype=np.uint8)
    cv2.rectangle(gray_img, (40, 40), (140, 140), 220, -1)
    cv2.circle(gray_img, (200, 100), 45, 160, -1)
    for i in range(60, 240, 20):
        cv2.line(gray_img, (i, 180), (i + 10, 260), 255, 2)
    bgr_img = cv2.cvtColor(gray_img, cv2.COLOR_GRAY2BGR)

# 2. ORB nesnesini oluştur ve öznitelikleri (Keypoints + Descriptors) çıkar
orb = cv2.ORB_create(nfeatures=500)
keypoints, descriptors = orb.detectAndCompute(gray_img, None)

print(f"Tespit edilen ORB anahtar noktası (keypoint) sayısı: {len(keypoints)}")
if descriptors is not None:
    print(f"Tanımlayıcı (descriptor) matrisi boyutu: {descriptors.shape}")  # (N, 32) -> 256 bit

# 3. Ölçek ve yönelim bilgisiyle ORB öznitelik resmini çiz
orb_rich_img = cv2.drawKeypoints(
    bgr_img,
    keypoints,
    None,
    color=(0, 255, 0),
    flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS,
)

# İsteğe bağlı: sonucu diske kaydet
cv2.imwrite("orb_feature_image.png", orb_rich_img)

# 4. Görselleştirme
plt.figure(figsize=(14, 5.5))

plt.subplot(1, 2, 1)
plt.imshow(cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB))
plt.title("Orijinal Görüntü")
plt.axis("off")

plt.subplot(1, 2, 2)
plt.imshow(cv2.cvtColor(orb_rich_img, cv2.COLOR_BGR2RGB))
plt.title(f"ORB Öznitelik Görüntüsü ({len(keypoints)} Keypoint)")
plt.axis("off")

plt.tight_layout()
plt.show()
