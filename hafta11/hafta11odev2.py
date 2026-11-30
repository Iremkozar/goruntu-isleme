import os
import cv2
import numpy as np
import matplotlib.pyplot as plt


def compute_lbp_image(gray_img: np.ndarray) -> np.ndarray:
    """3x3 komşuluk üzerinden klasik 8-bit LBP öznitelik görüntüsü üretir."""
    h, w = gray_img.shape
    img = gray_img.astype(np.int32)
    lbp = np.zeros((h, w), dtype=np.uint8)

    # 8 komşu ofseti: (dy, dx, bit_pozisyonu)
    neighbors = [
        (-1, -1, 7),
        (-1,  0, 6),
        (-1,  1, 5),
        ( 0,  1, 4),
        ( 1,  1, 3),
        ( 1,  0, 2),
        ( 1, -1, 1),
        ( 0, -1, 0),
    ]

    # Sınır pikselleri hariç iç bölgede vektörel karşılaştırma
    center = img[1:h-1, 1:w-1]
    lbp_inner = np.zeros((h - 2, w - 2), dtype=np.uint8)

    for dy, dx, bit in neighbors:
        neighbor_vals = img[1 + dy:h - 1 + dy, 1 + dx:w - 1 + dx]
        lbp_inner |= ((neighbor_vals >= center).astype(np.uint8) << bit)

    lbp[1:h-1, 1:w-1] = lbp_inner
    return lbp


# 1. Görseli yükle (dizindeki ilk görseli alır; yoksa örnek doku üretir)
image_files = [
    f for f in os.listdir(".")
    if f.lower().endswith((".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"))
    and not f.startswith("lbp_")
]

if image_files:
    img_path = image_files[0]
    gray = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    print(f"Kullanılan görsel: {img_path} ({gray.shape[1]}x{gray.shape[0]})")
else:
    print("Görsel bulunamadı, test için sentetik doku görüntüsü oluşturuldu.")
    yy, xx = np.mgrid[0:256, 0:256]
    gray = ((np.sin(xx / 8.0) * np.cos(yy / 8.0) + 1.0) * 127.5).astype(np.uint8)

# 2. LBP öznitelik görüntüsünü çıkar
lbp_img = compute_lbp_image(gray)

# 3. LBP öznitelik histogramını (256 bin) çıkar
lbp_hist = cv2.calcHist([lbp_img], [0], None, [256], [0, 256]).flatten()
lbp_hist_norm = lbp_hist / (lbp_hist.sum() + 1e-8)

# İsteğe bağlı: LBP görüntüsünü diske kaydet
cv2.imwrite("lbp_feature_image.png", lbp_img)

# 4. Görselleştirme
plt.figure(figsize=(15, 4.5))

plt.subplot(1, 3, 1)
plt.imshow(gray, cmap="gray")
plt.title("Girdi Görüntüsü (Gri)")
plt.axis("off")

plt.subplot(1, 3, 2)
plt.imshow(lbp_img, cmap="gray")
plt.title("LBP Öznitelik Görüntüsü")
plt.axis("off")

plt.subplot(1, 3, 3)
plt.plot(lbp_hist_norm, color="crimson", linewidth=1.2)
plt.title("LBP Öznitelik Histogramı")
plt.xlabel("LBP Kodu (0 - 255)")
plt.ylabel("Normalize Frekans")
plt.grid(alpha=0.3)

plt.tight_layout()
plt.show()
