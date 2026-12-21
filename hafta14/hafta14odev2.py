import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
from skimage.feature import hog
from sklearn.decomposition import PCA

CLASSES = ["airplanes", "Motorbikes", "watch", "bonsai", "butterfly"]
OUTPUT_DIR = "/content/dataset"
IMG_SIZE = (128, 128)

# 1. Görsel: Her sınıftan 1 örnek için 128x128 ROI, HSV Histogramı, LBP Haritası ve HoG
fig, axes = plt.subplots(len(CLASSES), 4, figsize=(15, 13))
fig.suptitle("Öznitelik Çıkarımı Görselleştirmesi (128x128 ROI | Renk Hist | LBP | HoG)", fontsize=14, y=1.01)

for row, cls in enumerate(CLASSES):
    cls_dir = os.path.join(OUTPUT_DIR, "train", cls)
    sample_path = os.path.join(cls_dir, sorted(os.listdir(cls_dir))[0])

    img_bgr = cv2.imread(sample_path)
    img_resized = cv2.resize(img_bgr, IMG_SIZE, interpolation=cv2.INTER_AREA)
    img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)
    img_gray = cv2.cvtColor(img_resized, cv2.COLOR_BGR2GRAY)

    # HSV Histogramı
    hsv = cv2.cvtColor(img_resized, cv2.COLOR_BGR2HSV)
    h_hist = cv2.calcHist([hsv], [0], None, [32], [0, 180]).flatten()
    s_hist = cv2.calcHist([hsv], [1], None, [32], [0, 256]).flatten()
    v_hist = cv2.calcHist([hsv], [2], None, [32], [0, 256]).flatten()

    # LBP Haritası
    center = img_gray[1:-1, 1:-1]
    lbp_map = np.zeros_like(center, dtype=np.uint8)
    neighbors = [
        img_gray[0:-2, 0:-2], img_gray[0:-2, 1:-1], img_gray[0:-2, 2:],
        img_gray[1:-1, 2:],   img_gray[2:,   2:],   img_gray[2:,   1:-1],
        img_gray[2:,   0:-2], img_gray[1:-1, 0:-2]
    ]
    for bit, nb in enumerate(neighbors):
        lbp_map |= ((nb >= center).astype(np.uint8) << bit)

    # HoG Görselleştirmesi
    _, hog_img = hog(
        img_gray,
        orientations=9,
        pixels_per_cell=(16, 16),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
        visualize=True
    )

    # Sütun 0: 128x128 ROI
    axes[row, 0].imshow(img_rgb)
    axes[row, 0].axis("off")
    axes[row, 0].text(-0.15, 0.5, cls, va="center", ha="right",
                      transform=axes[row, 0].transAxes, fontsize=11, fontweight="bold")

    # Sütun 1: HSV Renk Histogramı
    axes[row, 1].plot(h_hist, color="red", label="H")
    axes[row, 1].plot(s_hist, color="green", label="S")
    axes[row, 1].plot(v_hist, color="blue", label="V")
    axes[row, 1].set_xlim(0, 31)
    axes[row, 1].grid(alpha=0.3)
    if row == 0:
        axes[row, 1].legend(fontsize=8)

    # Sütun 2: LBP Haritası
    axes[row, 2].imshow(lbp_map, cmap="gray")
    axes[row, 2].axis("off")

    # Sütun 3: HoG
    axes[row, 3].imshow(hog_img, cmap="inferno")
    axes[row, 3].axis("off")

    if row == 0:
        axes[row, 0].set_title("128x128 ROI", fontweight="bold")
        axes[row, 1].set_title("HSV Renk Histogramı", fontweight="bold")
        axes[row, 2].set_title("LBP Haritası", fontweight="bold")
        axes[row, 3].set_title("HoG Özniteliği", fontweight="bold")

plt.tight_layout()
plt.show()

# 2. Görsel: Birleştirilmiş CV_32F Öznitelik Matrisinin 2D PCA Dağılımı
data = np.load("/content/features_caltech101.npz")
X_train = data["X_train"]
y_train = data["y_train"].flatten()

pca = PCA(n_components=2, random_state=42)
X_pca = pca.fit_transform(X_train)

plt.figure(figsize=(8, 6))
for idx, cls in enumerate(CLASSES):
    mask = (y_train == idx)
    plt.scatter(X_pca[mask, 0], X_pca[mask, 1], label=cls, alpha=0.75, s=40)

plt.title("Birleştirilmiş Öznitelik Matrisi (CV_32F) - 2D PCA Dağılımı")
plt.xlabel("PCA Bileşen 1")
plt.ylabel("PCA Bileşen 2")
plt.legend()
plt.grid(linestyle="--", alpha=0.4)
plt.tight_layout()
plt.show()
