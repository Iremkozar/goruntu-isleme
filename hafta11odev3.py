import os
import cv2
import numpy as np
import matplotlib.pyplot as plt

try:
    from skimage.feature import hog as skimage_hog
    HAS_SKIMAGE = True
except ImportError:
    HAS_SKIMAGE = False


def compute_hog_manual(gray_img: np.ndarray, cell_size=(8, 8), block_size=(2, 2), bins=9):
    """Sobel gradyanları ve blok normalizasyonu ile HOG vektörü ve görselleştirme matrisi üretir."""
    h, w = gray_img.shape
    cy, cx = cell_size
    by, bx = block_size

    trim_h = (h // cy) * cy
    trim_w = (w // cx) * cx
    img = gray_img[:trim_h, :trim_w].astype(np.float32)

    # 1. Yatay ve dikey gradyanlar (Sobel)
    gx = cv2.Sobel(img, cv2.CV_32F, 1, 0, ksize=1)
    gy = cv2.Sobel(img, cv2.CV_32F, 0, 1, ksize=1)

    magnitude = np.hypot(gx, gy)
    angle = np.rad2deg(np.arctan2(gy, gx)) % 180.0

    n_cells_y = trim_h // cy
    n_cells_x = trim_w // cx
    cell_hist = np.zeros((n_cells_y, n_cells_x, bins), dtype=np.float32)

    bin_width = 180.0 / bins

    # 2. Her hücre için yönelim histogramı oluştur
    for r in range(n_cells_y):
        for c in range(n_cells_x):
            m_patch = magnitude[r * cy:(r + 1) * cy, c * cx:(c + 1) * cx]
            a_patch = angle[r * cy:(r + 1) * cy, c * cx:(c + 1) * cx]

            bin_idx = np.floor(a_patch / bin_width).astype(np.int32) % bins
            for b in range(bins):
                cell_hist[r, c, b] = np.sum(m_patch[bin_idx == b])

    # 3. Blok normalizasyonu (L2-norm)
    n_blocks_y = n_cells_y - by + 1
    n_blocks_x = n_cells_x - bx + 1
    hog_blocks = []

    for r in range(n_blocks_y):
        for c in range(n_blocks_x):
            block = cell_hist[r:r + by, c:c + bx, :].flatten()
            norm = np.linalg.norm(block) + 1e-6
            hog_blocks.append(block / norm)

    hog_vector = np.concatenate(hog_blocks) if hog_blocks else np.array([], dtype=np.float32)

    # 4. Görselleştirme görüntüsü
    hog_vis = np.zeros((trim_h, trim_w), dtype=np.float32)
    max_val = np.max(cell_hist) + 1e-6

    for r in range(n_cells_y):
        for c in range(n_cells_x):
            center_x = c * cx + cx // 2
            center_y = r * cy + cy // 2
            radius = min(cx, cy) * 0.45

            for b in range(bins):
                strength = cell_hist[r, c, b] / max_val
                if strength < 0.15:
                    continue
                theta = np.deg2rad((b + 0.5) * bin_width - 90.0)
                dx = np.cos(theta) * radius * strength
                dy = np.sin(theta) * radius * strength

                pt1 = (int(round(center_x - dx)), int(round(center_y - dy)))
                pt2 = (int(round(center_x + dx)), int(round(center_y + dy)))
                cv2.line(hog_vis, pt1, pt2, float(strength * 255.0), 1)

    return hog_vector, hog_vis


# 1. Görseli yükle
image_files = [
    f for f in os.listdir(".")
    if f.lower().endswith((".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"))
    and not f.startswith("lbp_") and not f.startswith("hog_")
]

if image_files:
    img_path = image_files[0]
    gray = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    print(f"Kullanılan görsel: {img_path} ({gray.shape[1]}x{gray.shape[0]})")
else:
    print("Görsel bulunamadı, test için sentetik geometrik görüntü oluşturuldu.")
    gray = np.zeros((256, 256), dtype=np.uint8)
    cv2.rectangle(gray, (50, 50), (150, 150), 220, -1)
    cv2.circle(gray, (175, 175), 45, 140, -1)

# 2. HOG özniteliklerini çıkar
if HAS_SKIMAGE:
    hog_features, hog_image = skimage_hog(
        gray,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        visualize=True,
        feature_vector=True,
    )
else:
    hog_features, hog_image = compute_hog_manual(gray, cell_size=(8, 8), block_size=(2, 2), bins=9)

print(f"Çıkarılan HOG öznitelik vektörü boyutu: {hog_features.shape[0]}")

hog_vis_u8 = np.clip(
    (hog_image / (np.max(hog_image) + 1e-8)) * 255.0, 0, 255
).astype(np.uint8)
cv2.imwrite("hog_feature_image.png", hog_vis_u8)

# 3. Görselleştirme
plt.figure(figsize=(15, 4.8))

plt.subplot(1, 3, 1)
plt.imshow(gray, cmap="gray")
plt.title("Girdi Görüntüsü (Gri)")
plt.axis("off")

plt.subplot(1, 3, 2)
plt.imshow(hog_image, cmap="inferno")
plt.title("HOG Öznitelik Görüntüsü")
plt.axis("off")

plt.subplot(1, 3, 3)
plt.plot(hog_features[:300], color="teal", linewidth=1.0)
plt.title("HOG Öznitelik Vektörü (İlk 300 Boyut)")
plt.xlabel("Öznitelik İndeksi")
plt.ylabel("Normalize Değer")
plt.grid(alpha=0.3)

plt.tight_layout()
plt.show()
