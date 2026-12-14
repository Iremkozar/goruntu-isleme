import os
import cv2
import numpy as np
import matplotlib.pyplot as plt


def cosine_similarity(vec_a: np.ndarray, vec_b: np.ndarray, eps: float = 1e-12) -> float:
    """
    İki vektör arasındaki kosinüs benzerliğini döndürür.
    Değer aralığı [-1, 1] (negatif olmayan vektörlerde [0, 1]); 1'e yaklaştıkça benzerlik artar.
    """
    a = np.asarray(vec_a, dtype=np.float64).ravel()
    b = np.asarray(vec_b, dtype=np.float64).ravel()
    if a.shape != b.shape:
        raise ValueError(f"Vektör boyutları uyuşmuyor: {a.shape} vs {b.shape}")

    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)
    if norm_a < eps or norm_b < eps:
        return 0.0
    return float(np.dot(a, b) / (norm_a * norm_b))


def cosine_distance(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    """Kosinüs uzaklığı: 1 - kosinüs benzerliği (0'a yaklaştıkça yakınlık artar)."""
    return float(1.0 - cosine_similarity(vec_a, vec_b))


def euclidean_distance(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    """Öklid (L2) uzaklığı: 0'a yaklaştıkça vektörler birbirine daha yakındır."""
    a = np.asarray(vec_a, dtype=np.float64).ravel()
    b = np.asarray(vec_b, dtype=np.float64).ravel()
    if a.shape != b.shape:
        raise ValueError(f"Vektör boyutları uyuşmuyor: {a.shape} vs {b.shape}")
    return float(np.linalg.norm(a - b))


def manhattan_l1_distance(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    """L1 (Manhattan) uzaklığı: mutlak farkların toplamı."""
    a = np.asarray(vec_a, dtype=np.float64).ravel()
    b = np.asarray(vec_b, dtype=np.float64).ravel()
    if a.shape != b.shape:
        raise ValueError(f"Vektör boyutları uyuşmuyor: {a.shape} vs {b.shape}")
    return float(np.sum(np.abs(a - b)))


def histogram_intersection(hist_a: np.ndarray, hist_b: np.ndarray, eps: float = 1e-12) -> float:
    """
    Histogram kesişimi: sum(min(a_i, b_i)), normalize edilmiş histogramlarda [0, 1] aralığındadır.
    1'e yaklaştıkça dağılımlar o kadar benzerdir.
    """
    a = np.asarray(hist_a, dtype=np.float64).ravel()
    b = np.asarray(hist_b, dtype=np.float64).ravel()
    if a.shape != b.shape:
        raise ValueError(f"Vektör boyutları uyuşmuyor: {a.shape} vs {b.shape}")

    denom = min(float(np.sum(a)), float(np.sum(b)))
    if denom < eps:
        return 0.0
    return float(np.sum(np.minimum(a, b)) / denom)


def extract_hsv_hist_vector(img_bgr: np.ndarray, roi_xywh: tuple[int, int, int, int], bins: int = 16) -> np.ndarray:
    x, y, w, h = roi_xywh
    roi = img_bgr[y : y + h, x : x + w]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    parts = []
    for ch, rng in zip(range(3), [[0, 180], [0, 256], [0, 256]]):
        h_ch = cv2.calcHist([hsv], [ch], None, [bins], rng).flatten().astype(np.float32)
        s = float(np.sum(h_ch))
        if s > 0:
            h_ch /= s
        parts.append(h_ch)
    return np.concatenate(parts)


# --- İki ROI Öznitelik Vektörü Üzerinde Test ---
if os.path.exists("images-4.jpeg"):
    img = cv2.imread("images-4.jpeg")
    ih, iw = img.shape[:2]
    # Benzer/aynı bölge civarı iki ROI ile farklı bir sebze ROI'si
    roi_1 = (int(iw * 0.56), int(ih * 0.36), int(iw * 0.14), int(ih * 0.35))
    roi_2 = (int(iw * 0.58), int(ih * 0.38), int(iw * 0.14), int(ih * 0.35))  # kısmen örtüşen yakın ROI
    roi_3 = (int(iw * 0.04), int(ih * 0.35), int(iw * 0.15), int(ih * 0.40))  # sol taraftaki farklı bölge
else:
    # Dosya yoksa sentetik iki bölge üret
    img = np.zeros((300, 500, 3), dtype=np.uint8)
    img[:, :250] = (35, 50, 210)   # kırmızımsı bölge
    img[:, 250:] = (45, 165, 55)  # yeşilimsi bölge
    roi_1 = (40, 60, 120, 120)
    roi_2 = (55, 70, 120, 120)
    roi_3 = (280, 60, 120, 120)

v1 = extract_hsv_hist_vector(img, roi_1, bins=16)
v2 = extract_hsv_hist_vector(img, roi_2, bins=16)
v3 = extract_hsv_hist_vector(img, roi_3, bins=16)

for pair_name, va, vb in [("ROI_1 vs ROI_2 (Yakın/Örtüşen)", v1, v2), ("ROI_1 vs ROI_3 (Farklı Bölge)", v1, v3)]:
    print(f"=== {pair_name} ===")
    print(f"  Kosinüs Benzerliği   : {cosine_similarity(va, vb):.4f}")
    print(f"  Kosinüs Uzaklığı     : {cosine_distance(va, vb):.4f}")
    print(f"  Öklid (L2) Uzaklığı  : {euclidean_distance(va, vb):.4f}")
    print(f"  Manhattan (L1) Fark  : {manhattan_l1_distance(va, vb):.4f}")
    print(f"  Histogram Kesişimi   : {histogram_intersection(va, vb):.4f}")

# Görselleştirme
vis = img.copy()
for box, col, tag in [(roi_1, (0, 255, 0), "ROI_1"), (roi_2, (255, 255, 0), "ROI_2"), (roi_3, (0, 165, 255), "ROI_3")]:
    x, y, w, h = box
    cv2.rectangle(vis, (x, y), (x + w, y + h), col, 2)
    cv2.putText(vis, tag, (x, max(16, y - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 2)

plt.figure(figsize=(8, 4.5))
plt.imshow(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB))
plt.title(f"Kosinüs Benzerliği -> (1,2): {cosine_similarity(v1, v2):.3f} | (1,3): {cosine_similarity(v1, v3):.3f}")
plt.axis("off")
plt.tight_layout()
plt.savefig("yakinlik_olcutleri_roi.png", dpi=180, bbox_inches="tight")
plt.show()
