import os
import cv2
import numpy as np
import matplotlib.pyplot as plt

try:
    from skimage.feature import hog as sk_hog
    HAS_SKIMAGE = True
except ImportError:
    HAS_SKIMAGE = False


def crop_roi(img_bgr: np.ndarray, roi_xywh: tuple[int, int, int, int]) -> np.ndarray:
    x, y, w, h = roi_xywh
    h_img, w_img = img_bgr.shape[:2]
    x0 = max(0, min(x, w_img - 1))
    y0 = max(0, min(y, h_img - 1))
    x1 = max(x0 + 1, min(x + w, w_img))
    y1 = max(y0 + 1, min(y + h, h_img))
    roi = img_bgr[y0:y1, x0:x1]
    if roi.size == 0:
        raise ValueError("Seçilen ROI boş.")
    return roi


def lbp_histogram_vector(roi_gray: np.ndarray, n_bins: int = 256, normalize: bool = True) -> np.ndarray:
    """
    8 komşulu (3x3) standart LBP kodunu hesaplar ve 1D histogram vektörüne çevirir.
    """
    g = roi_gray.astype(np.float32)
    h, w = g.shape
    if h < 3 or w < 3:
        return np.zeros(n_bins, dtype=np.float32)

    center = g[1:-1, 1:-1]
    # Saat yönünde 8 komşu (sol-üstten başlayarak)
    neighbors = [
        g[0:-2, 0:-2],  # bit 0
        g[0:-2, 1:-1],  # bit 1
        g[0:-2, 2:  ],  # bit 2
        g[1:-1, 2:  ],  # bit 3
        g[2:  , 2:  ],  # bit 4
        g[2:  , 1:-1],  # bit 5
        g[2:  , 0:-2],  # bit 6
        g[1:-1, 0:-2],  # bit 7
    ]

    lbp_code = np.zeros_like(center, dtype=np.uint8)
    for bit_idx, nb in enumerate(neighbors):
        lbp_code |= ((nb >= center).astype(np.uint8) << bit_idx)

    hist = cv2.calcHist([lbp_code], [0], None, [n_bins], [0, 256]).flatten().astype(np.float32)
    if normalize:
        s = float(np.sum(hist))
        if s > 0:
            hist /= s
    return hist


def hog_feature_vector(roi_gray: np.ndarray, pixels_per_cell: tuple[int, int] = (8, 8), num_bins: int = 9) -> np.ndarray:
    """
    ROI için HoG öznitelik vektörü üretir (skimage varsa kullanır, yoksa OpenCV gradyan tabanlı hesaplar).
    """
    # Boyutları hücre boyutunun katına yuvarla (en az 2x2 hücre)
    pc_y, pc_x = pixels_per_cell
    h, w = roi_gray.shape
    target_h = max(pc_y * 2, (h // pc_y) * pc_y)
    target_w = max(pc_x * 2, (w // pc_x) * pc_x)
    resized = cv2.resize(roi_gray, (target_w, target_h), interpolation=cv2.INTER_AREA)

    if HAS_SKIMAGE:
        vec = sk_hog(
            resized,
            orientations=num_bins,
            pixels_per_cell=(pc_y, pc_x),
            cells_per_block=(2, 2),
            block_norm="L2-Hys",
            feature_vector=True,
        )
        return vec.astype(np.float32)

    # OpenCV yedek HoG (hücre bazlı yönlü gradyan histogramı + L2 blok normalizasyonu)
    gx = cv2.Sobel(resized.astype(np.float32), cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(resized.astype(np.float32), cv2.CV_32F, 0, 1, ksize=3)
    mag, angle = cv2.cartToPolar(gx, gy, angleInDegrees=True)
    angle = np.mod(angle, 180.0)  # işaretsiz gradyan [0, 180)

    n_cells_y = target_h // pc_y
    n_cells_x = target_w // pc_x
    cell_hists = np.zeros((n_cells_y, n_cells_x, num_bins), dtype=np.float32)
    bin_width = 180.0 / num_bins

    for cy in range(n_cells_y):
        for cx in range(n_cells_x):
            m_cell = mag[cy * pc_y : (cy + 1) * pc_y, cx * pc_x : (cx + 1) * pc_x]
            a_cell = angle[cy * pc_y : (cy + 1) * pc_y, cx * pc_x : (cx + 1) * pc_x]
            b_idx = np.clip((a_cell / bin_width).astype(np.int32), 0, num_bins - 1)
            for b in range(num_bins):
                cell_hists[cy, cx, b] = float(np.sum(m_cell[b_idx == b]))

    # 2x2 blok normalizasyonu
    blocks = []
    for by in range(n_cells_y - 1):
        for bx in range(n_cells_x - 1):
            blk = cell_hists[by : by + 2, bx : bx + 2, :].flatten()
            norm = float(np.linalg.norm(blk)) + 1e-6
            blocks.append(blk / norm)

    return np.concatenate(blocks).astype(np.float32)


def other_roi_features_vector(roi_bgr: np.ndarray, color_bins: int = 16) -> np.ndarray:
    """
    Diğer öznitelikler:
    1) Normalize HSV renk histogramı (3 * color_bins)
    2) Gri seviye istatistiksel momentler (ortalama, std, çarpıklık, basıklık - 4 eleman)
    3) Log-dönüşümlü Hu momentleri (7 eleman)
    """
    hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
    ranges = [[0, 180], [0, 256], [0, 256]]
    color_parts = []
    for ch in range(3):
        h_ch = cv2.calcHist([hsv], [ch], None, [color_bins], ranges[ch]).flatten().astype(np.float32)
        s = float(np.sum(h_ch))
        if s > 0:
            h_ch /= s
        color_parts.append(h_ch)
    color_vec = np.concatenate(color_parts)

    gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    mean_val = float(np.mean(gray))
    std_val = float(np.std(gray)) + 1e-6
    centered = (gray - mean_val) / std_val
    skew_val = float(np.mean(centered ** 3))
    kurt_val = float(np.mean(centered ** 4))
    stat_vec = np.array([mean_val / 255.0, std_val / 255.0, skew_val, kurt_val], dtype=np.float32)

    hu = cv2.HuMoments(cv2.moments(gray)).flatten()
    hu_vec = np.array(
        [-np.sign(m) * np.log10(np.abs(m) + 1e-12) for m in hu],
        dtype=np.float32,
    )

    return np.concatenate([color_vec, stat_vec, hu_vec]).astype(np.float32)


# --- Örnek Çalıştırma ---
candidates = ["images-4.jpeg", "meyve_sebze.jpg", "meyve_sebze.png", "fikstur_A_3.jpg", "fikstur_A.jpg"]
img_path = next((p for p in candidates if os.path.exists(p)), None)

if img_path is not None:
    img_bgr = cv2.imread(img_path)
    ih, iw = img_bgr.shape[:2]
    roi_box = (int(iw * 0.56), int(ih * 0.36), int(iw * 0.18), int(ih * 0.42))
else:
    # Dosya yoksa sentetik test görüntüsü üret
    img_bgr = np.full((300, 400, 3), (140, 160, 180), dtype=np.uint8)
    cv2.circle(img_bgr, (200, 150), 55, (40, 60, 210), -1)
    roi_box = (130, 80, 140, 140)

roi_bgr = crop_roi(img_bgr, roi_box)
roi_gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)

vec_lbp = lbp_histogram_vector(roi_gray, n_bins=256, normalize=True)
vec_hog = hog_feature_vector(roi_gray, pixels_per_cell=(8, 8), num_bins=9)
vec_other = other_roi_features_vector(roi_bgr, color_bins=16)
vec_combined = np.concatenate([vec_lbp, vec_hog, vec_other]).astype(np.float32)

print(f"ROI (x, y, w, h)         : {roi_box} -> kırpılan boyut: {roi_bgr.shape[1]}x{roi_bgr.shape[0]}")
print(f"LBP Histogram Vektörü    : {vec_lbp.shape} | L1 toplam: {np.sum(vec_lbp):.4f}")
print(f"HoG Öznitelik Vektörü    : {vec_hog.shape} | L2 norm  : {np.linalg.norm(vec_hog):.4f}")
print(f"Diğer Öznitelik Vektörü  : {vec_other.shape} | L2 norm  : {np.linalg.norm(vec_other):.4f}")
print(f"Birleşik 1D Vektör        : {vec_combined.shape} (toplam {vec_combined.size} boyut)")

# --- Görselleştirme ---
vis = img_bgr.copy()
x, y, w, h = roi_box
cv2.rectangle(vis, (x, y), (x + w, y + h), (0, 255, 0), 2)

fig, axes = plt.subplots(2, 2, figsize=(13, 8))

axes[0, 0].imshow(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB))
axes[0, 0].set_title("Görsel ve ROI")
axes[0, 0].axis("off")

axes[0, 1].plot(vec_lbp, color="tab:purple", linewidth=1.2)
axes[0, 1].set_title(f"LBP Histogram Vektörü ({vec_lbp.size}D)")
axes[0, 1].set_xlabel("LBP Kodu")
axes[0, 1].grid(True, alpha=0.3)

axes[1, 0].plot(vec_hog, color="tab:green", linewidth=1.0)
axes[1, 0].set_title(f"HoG Öznitelik Vektörü ({vec_hog.size}D)")
axes[1, 0].set_xlabel("HoG Vektör İndeksi")
axes[1, 0].grid(True, alpha=0.3)

axes[1, 1].bar(np.arange(vec_other.size), vec_other, color="tab:orange")
axes[1, 1].set_title(f"Diğer Öznitelikler: Renk + İstatistik + Hu ({vec_other.size}D)")
axes[1, 1].set_xlabel("Vektör İndeksi")
axes[1, 1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("roi_lbp_hog_diger_vektorler.png", dpi=180, bbox_inches="tight")
plt.show()
